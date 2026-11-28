//! Native Linux ELF64 GOT/PLT runtime hooker (zero external hooking dependencies).
//! Works on both x86_64 and aarch64 for runtime `dlopen`/`ptrace` injection as well as `LD_PRELOAD`.

#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

use once_cell::sync::Lazy;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

const PT_DYNAMIC: u32 = 2;
const DT_NULL: i64 = 0;
const DT_PLTRELSZ: i64 = 2;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_RELAENT: i64 = 9;
const DT_PLTREL: i64 = 20;
const DT_JMPREL: i64 = 23;

#[cfg(target_arch = "x86_64")]
const R_GLOB_DAT: u32 = 6;
#[cfg(target_arch = "x86_64")]
const R_JUMP_SLOT: u32 = 7;

#[cfg(target_arch = "aarch64")]
const R_GLOB_DAT: u32 = 1025;
#[cfg(target_arch = "aarch64")]
const R_JUMP_SLOT: u32 = 1026;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const R_GLOB_DAT: u32 = u32::MAX;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const R_JUMP_SLOT: u32 = u32::MAX;

#[repr(C)]
struct Elf64Dyn {
    d_tag: i64,
    d_val: u64,
}

#[repr(C)]
struct Elf64Rela {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
}

#[repr(C)]
struct Elf64Sym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

struct PatchedSlot {
    slot_addr: usize,
    orig_val: usize,
    orig_prot: libc::c_int,
}

static PATCHED_SLOTS: Lazy<Mutex<Vec<PatchedSlot>>> = Lazy::new(|| Mutex::new(Vec::new()));

fn page_size() -> usize {
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if sz > 0 {
        sz as usize
    } else {
        4096
    }
}

fn query_self_page_prot(addr: usize) -> libc::c_int {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return libc::PROT_READ | libc::PROT_WRITE;
    };
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let Some((s_hex, e_hex)) = range.split_once('-') else {
            continue;
        };
        let Ok(start) = usize::from_str_radix(s_hex, 16) else {
            continue;
        };
        let Ok(end) = usize::from_str_radix(e_hex, 16) else {
            continue;
        };
        if addr >= start && addr < end {
            let mut prot = 0;
            if perms.contains('r') {
                prot |= libc::PROT_READ;
            }
            if perms.contains('w') {
                prot |= libc::PROT_WRITE;
            }
            if perms.contains('x') {
                prot |= libc::PROT_EXEC;
            }
            return prot;
        }
    }
    libc::PROT_READ | libc::PROT_WRITE
}

unsafe fn write_got_slot(slot_addr: usize, new_val: usize, restore_prot: libc::c_int) -> bool {
    let ps = page_size();
    let page_start = slot_addr & !(ps - 1);
    if libc::mprotect(
        page_start as *mut c_void,
        ps,
        libc::PROT_READ | libc::PROT_WRITE,
    ) != 0
    {
        return false;
    }
    std::ptr::write_volatile(slot_addr as *mut usize, new_val);
    let _ = libc::mprotect(page_start as *mut c_void, ps, restore_prot);
    true
}

fn fix_dyn_ptr(val: u64, base: usize) -> usize {
    let v = val as usize;
    if v == 0 {
        return 0;
    }
    if base != 0 && v < base {
        base.wrapping_add(v)
    } else {
        v
    }
}

struct PatchCtx<'a> {
    target_sym: &'a [u8],
    hook_addr: usize,
    skip_addr: usize,
    patched: Vec<PatchedSlot>,
}

unsafe fn scan_rela_table(
    base: usize,
    table_addr: usize,
    table_size: usize,
    ent_size: usize,
    symtab: usize,
    strtab: usize,
    ctx: &mut PatchCtx<'_>,
) {
    if table_addr == 0 || table_size == 0 || ent_size < std::mem::size_of::<Elf64Rela>() {
        return;
    }
    let count = table_size / ent_size;
    for i in 0..count {
        let rela = &*((table_addr + i * ent_size) as *const Elf64Rela);
        let r_type = (rela.r_info & 0xFFFF_FFFF) as u32;
        if r_type != R_JUMP_SLOT && r_type != R_GLOB_DAT {
            continue;
        }
        let sym_idx = (rela.r_info >> 32) as usize;
        let sym = &*(symtab as *const Elf64Sym).add(sym_idx);
        let name_ptr = (strtab + sym.st_name as usize) as *const c_char;
        let name = CStr::from_ptr(name_ptr).to_bytes();
        if name != ctx.target_sym {
            continue;
        }

        let slot_addr = base.wrapping_add(rela.r_offset as usize);
        let cur_val = std::ptr::read_volatile(slot_addr as *const usize);
        if cur_val == ctx.hook_addr || (ctx.skip_addr != 0 && cur_val == ctx.skip_addr) {
            continue;
        }

        let orig_prot = query_self_page_prot(slot_addr);
        if write_got_slot(slot_addr, ctx.hook_addr, orig_prot) {
            ctx.patched.push(PatchedSlot {
                slot_addr,
                orig_val: cur_val,
                orig_prot,
            });
        }
    }
}

unsafe extern "C" fn phdr_patch_cb(
    info: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    data: *mut c_void,
) -> libc::c_int {
    if info.is_null() || data.is_null() {
        return 0;
    }
    let ctx = &mut *(data as *mut PatchCtx<'_>);
    let name_ptr = (*info).dlpi_name;
    if !name_ptr.is_null() && *name_ptr != 0 {
        let name = CStr::from_ptr(name_ptr).to_string_lossy().to_ascii_lowercase();
        if name.contains("sensory_payload") || name.contains("linux-vdso") {
            return 0;
        }
    }

    let base = (*info).dlpi_addr as usize;
    let phdr = (*info).dlpi_phdr;
    let phnum = (*info).dlpi_phnum as usize;
    if phdr.is_null() || phnum == 0 {
        return 0;
    }

    let mut dyn_addr: usize = 0;
    for i in 0..phnum {
        let seg = &*phdr.add(i);
        if seg.p_type == PT_DYNAMIC {
            dyn_addr = base.wrapping_add(seg.p_vaddr as usize);
            break;
        }
    }
    if dyn_addr == 0 {
        return 0;
    }

    let mut strtab: usize = 0;
    let mut symtab: usize = 0;
    let mut jmprel: usize = 0;
    let mut pltrelsz: usize = 0;
    let mut pltrel: i64 = 0;
    let mut rela: usize = 0;
    let mut relasz: usize = 0;
    let mut relaent: usize = std::mem::size_of::<Elf64Rela>();

    let mut d = dyn_addr as *const Elf64Dyn;
    while (*d).d_tag != DT_NULL {
        match (*d).d_tag {
            DT_STRTAB => strtab = fix_dyn_ptr((*d).d_val, base),
            DT_SYMTAB => symtab = fix_dyn_ptr((*d).d_val, base),
            DT_JMPREL => jmprel = fix_dyn_ptr((*d).d_val, base),
            DT_PLTRELSZ => pltrelsz = (*d).d_val as usize,
            DT_PLTREL => pltrel = (*d).d_val as i64,
            DT_RELA => rela = fix_dyn_ptr((*d).d_val, base),
            DT_RELASZ => relasz = (*d).d_val as usize,
            DT_RELAENT => {
                if (*d).d_val > 0 {
                    relaent = (*d).d_val as usize;
                }
            }
            _ => {}
        }
        d = d.add(1);
    }

    if strtab == 0 || symtab == 0 {
        return 0;
    }

    if pltrel == DT_RELA {
        scan_rela_table(
            base,
            jmprel,
            pltrelsz,
            std::mem::size_of::<Elf64Rela>(),
            symtab,
            strtab,
            ctx,
        );
    }
    scan_rela_table(base, rela, relasz, relaent, symtab, strtab, ctx);
    0
}

/// Patch GOT/PLT entries for `symbol` across all loaded ELF objects (excluding `libsensory_payload`).
/// Returns the number of GOT/PLT slots redirected to `hook_addr`.
pub unsafe fn patch_symbol(symbol: &str, hook_addr: usize, skip_addr: usize) -> usize {
    let mut ctx = PatchCtx {
        target_sym: symbol.as_bytes(),
        hook_addr,
        skip_addr,
        patched: Vec::new(),
    };
    libc::dl_iterate_phdr(Some(phdr_patch_cb), &mut ctx as *mut PatchCtx<'_> as *mut c_void);
    let count = ctx.patched.len();
    if let Ok(mut slots) = PATCHED_SLOTS.lock() {
        slots.extend(ctx.patched);
    }
    count
}

/// Restore all GOT/PLT slots modified by `patch_symbol`.
pub unsafe fn restore_all() {
    if let Ok(mut slots) = PATCHED_SLOTS.lock() {
        for s in slots.drain(..) {
            let _ = write_got_slot(s.slot_addr, s.orig_val, s.orig_prot);
        }
    }
}
