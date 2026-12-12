//! Any text must parse to `Ok` or `Err`, never panic, and so must every
//! operation on a structure the parser accepted.
#![no_main]

use ferritin_core::load_structure_from_string;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Ok(ac) = load_structure_from_string(text, "pdb") {
        let _ = ac.to_model();
        let _ = ac.iter_chains().map(|c| c.residue_count()).sum::<usize>();
        let _ = ac.filter(&vec![true; ac.get_size()]);
    }
});
