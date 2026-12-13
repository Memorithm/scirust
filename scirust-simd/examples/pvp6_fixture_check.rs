//! Read the SML PVP6 v1 fixture in structural or numerical mode.
//! For corpus identity as well, use scripts/check-pvp6-values.sh.
//! The numerical check is local to this fixture and makes no timing claim.

use scirust_simd::pvp::{
    PvpBitplanesV1, PvpLayoutV1, direct_subset_zeta_oracle_v1, pascal_subset_zeta_auto_in_place,
};
use std::env;
use std::fs;

const DENSITIES: [u32; 4] = [4, 32, 256, 1024];
const SCHEDULES: [&str; 3] = ["AFFINE_UNIFORM", "LOW_POPCOUNT", "HIGH_POPCOUNT"];
const ADDRESSES: usize = 2048;
const GATES: usize = 16;
const WORDS: usize = ADDRESSES / 64;
const QUERY_ROWS: usize = SCHEDULES.len() * ADDRESSES;
const OUTPUT_ROWS: usize = QUERY_ROWS * DENSITIES.len();
const BANK_ROWS: usize = DENSITIES.len() * GATES * WORDS;

fn arguments() -> (String, bool) {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice()
    {
        [flag, path] if flag == "--fixture" => (path.clone(), false),
        [flag, path, mode] if flag == "--fixture" && mode == "--verify-values" =>
        {
            (path.clone(), true)
        },
        _ =>
        {
            eprintln!("usage: pvp6_fixture_check --fixture PATH [--verify-values]");
            std::process::exit(2);
        },
    }
}

fn schedule_addresses(name: &str) -> Vec<usize> {
    let mut addresses: Vec<_> = (0..ADDRESSES).collect();
    match name
    {
        "AFFINE_UNIFORM" =>
        {
            for x in &mut addresses
            {
                *x = (405 * *x + 17) % ADDRESSES;
            }
        },
        "LOW_POPCOUNT" => addresses.sort_unstable_by_key(|&x| (x.count_ones(), x)),
        "HIGH_POPCOUNT" =>
        {
            addresses.sort_unstable_by_key(|&x| (std::cmp::Reverse(x.count_ones()), x))
        },
        _ => unreachable!("fixed schedule names"),
    }
    addresses
}

fn replay_bank(density: u32, coefficients: &[u64], truth: &[u64]) -> PvpBitplanesV1 {
    assert_eq!(coefficients.len(), GATES * WORDS);
    assert_eq!(truth.len(), GATES * WORDS);
    for gate in coefficients.as_chunks::<WORDS>().0
    {
        assert_eq!(
            gate.iter().map(|w| w.count_ones()).sum::<u32>(),
            density,
            "coefficient density"
        );
    }
    let layout = PvpLayoutV1::new(ADDRESSES, GATES).unwrap();
    // The oracle walks submasks directly in gate-major coefficients.
    // The candidate transposes and then executes the staged XOR butterfly.
    let oracle = direct_subset_zeta_oracle_v1(layout, coefficients).unwrap();
    let mut candidate = PvpBitplanesV1::from_gate_major_words(layout, coefficients).unwrap();
    pascal_subset_zeta_auto_in_place(&mut candidate).unwrap();
    for (address, (actual, expected)) in candidate.words().iter().zip(oracle.words()).enumerate()
    {
        assert_eq!(
            actual, expected,
            "oracle mismatch at density {density}, address {address}"
        );
    }
    for (i, (&expected, actual)) in truth
        .iter()
        .zip(candidate.to_gate_major_words().unwrap())
        .enumerate()
    {
        assert_eq!(
            actual, expected,
            "BANK truth mismatch at density {density}, word {i}"
        );
    }
    candidate
}

fn parse_word(raw: &str, field: &str) -> u64 {
    assert_eq!(raw.len(), 16, "{field} must contain exactly 16 hex digits");
    assert!(
        raw.bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "{field} must use lowercase hexadecimal"
    );
    u64::from_str_radix(raw, 16).unwrap_or_else(|_| panic!("{field} is not hexadecimal"))
}

fn main() {
    let (path, verify) = arguments();
    let text = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
    assert!(
        text.is_ascii() && !text.contains('\r') && text.ends_with('\n'),
        "expected ASCII with LF line endings"
    );
    let mut lines = text.lines();
    assert_eq!(
        lines.clone().count(),
        2 + BANK_ROWS + QUERY_ROWS + OUTPUT_ROWS,
        "unexpected record count"
    );
    assert_eq!(
        lines.next(),
        Some("PVP6_FIXTURE,1,K,2048,G,16,word_bits,64,bit_order,lsb0")
    );

    // Comparing the complete ordered keys also rejects duplicate or missing records.
    let mut banks = Vec::new();
    for density in DENSITIES
    {
        let mut coefficients = Vec::with_capacity(GATES * WORDS);
        let mut truth = Vec::with_capacity(GATES * WORDS);
        for gate in 0..GATES
        {
            for word in 0..WORDS
            {
                let mut row = lines.next().unwrap().split(',');
                assert_eq!(row.next(), Some("BANK"));
                assert_eq!(row.next().unwrap(), density.to_string());
                assert_eq!(row.next().unwrap(), gate.to_string());
                assert_eq!(row.next().unwrap(), word.to_string());
                coefficients.push(parse_word(row.next().unwrap(), "coefficient_hex"));
                truth.push(parse_word(row.next().unwrap(), "truth_hex"));
                assert!(row.next().is_none(), "extra BANK field");
            }
        }
        if verify
        {
            banks.push(replay_bank(density, &coefficients, &truth));
        }
    }
    for schedule in SCHEDULES
    {
        let addresses = schedule_addresses(schedule);
        for (position, address) in addresses.iter().enumerate()
        {
            assert_eq!(
                lines.next().unwrap(),
                format!("QUERY,{schedule},{position},{address}"),
                "QUERY schedule mismatch"
            );
        }
        for (index, density) in DENSITIES.into_iter().enumerate()
        {
            for (position, &address) in addresses.iter().enumerate()
            {
                let (key, raw) = lines.next().unwrap().rsplit_once(',').expect("OUTPUT row");
                assert_eq!(key, format!("OUTPUT,{density},{schedule},{position}"));
                let word = parse_word(raw, "word_hex");
                assert_eq!(word >> GATES, 0, "OUTPUT padding bits must be zero");
                if verify
                {
                    assert_eq!(
                        word,
                        banks[index].words()[address],
                        "OUTPUT mismatch at {density}, {schedule}, {position}"
                    );
                }
            }
        }
    }
    assert_eq!(
        lines.next(),
        Some("END,banks,4,bank_words,2048,query_rows,6144,output_rows,24576")
    );
    assert!(lines.next().is_none());
    let status = if verify { "values-ok" } else { "structural-ok" };
    println!(
        "{{\"contract\":\"sml-pvp6-anf-fixture/v1\",\"banks\":2048,\"query_rows\":6144,\"output_rows\":24576,\"status\":\"{status}\",\"semantic_oracle\":\"sml-owned\"}}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_match_contract_and_visit_every_address() {
        for (schedule, prefix) in
            SCHEDULES
                .into_iter()
                .zip([[17, 422, 827], [0, 1, 2], [2047, 1023, 1535]])
        {
            let mut addresses = schedule_addresses(schedule);
            assert_eq!(addresses[..3], prefix);
            addresses.sort_unstable();
            assert!(addresses.into_iter().eq(0..ADDRESSES));
        }
    }

    #[test]
    fn independent_four_monomial_truth_and_corruption() {
        // 1 XOR x0 XOR x1 XOR x0*x1 is one iff the two low bits are zero.
        let mut coefficients = vec![0; GATES * WORDS];
        for gate in coefficients.as_chunks_mut::<WORDS>().0
        {
            gate[0] = 15;
        }
        let mut truth = vec![0x1111_1111_1111_1111; GATES * WORDS];
        let bank = replay_bank(4, &coefficients, &truth);
        for (address, &word) in bank.words().iter().enumerate()
        {
            assert_eq!(word, if address % 4 == 0 { 0xffff } else { 0 });
        }
        truth[GATES * WORDS - 1] ^= 1;
        assert!(std::panic::catch_unwind(|| replay_bank(4, &coefficients, &truth)).is_err());
    }
}
