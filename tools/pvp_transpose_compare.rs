//! Compare the two packed PVP conversions across two revisions.
//! See docs/PVP_TRANSPOSE.md for standalone rustc commands.
use std::hint::black_box;
use std::time::Instant;

fn sample<F: FnMut()>(mut task: F) -> u128 {
    let start = Instant::now();
    task();
    start.elapsed().as_nanos()
}

fn main() {
    println!("pattern,addresses,gates,input_bytes,output_bytes,round,first,before_ns,after_ns");
    let g = 25_000;
    for k in [64_usize, 1024, 4096]
    {
        let old = before::PvpLayoutV1::new(k, g).unwrap();
        let new = after::PvpLayoutV1::new(k, g).unwrap();
        for pattern in ["dense", "sparse", "zero"]
        {
            let mut rng = 42_u64;
            let source: Vec<u64> = (0..old.gate_major_storage_words().unwrap())
                .map(|i| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    match pattern
                    {
                        "dense" => rng,
                        "sparse" if i % (k / 64) == 0 => 1 << (rng % 64),
                        _ => 0,
                    }
                })
                .collect();
            let a = before::PvpBitplanesV1::from_gate_major_words(old, &source).unwrap();
            let b = after::PvpBitplanesV1::from_gate_major_words(new, &source).unwrap();
            assert_eq!(a.words(), b.words());
            assert_eq!(a.to_gate_major_words().unwrap(), source);
            assert_eq!(b.to_gate_major_words().unwrap(), source);
            drop((a, b));
            let original = || {
                let bits =
                    before::PvpBitplanesV1::from_gate_major_words(old, black_box(&source)).unwrap();
                black_box(bits.to_gate_major_words().unwrap());
            };
            let candidate = || {
                let bits =
                    after::PvpBitplanesV1::from_gate_major_words(new, black_box(&source)).unwrap();
                black_box(bits.to_gate_major_words().unwrap());
            };
            for i in 0..14
            {
                let (t0, t1, first) = if i % 2 == 0
                {
                    (sample(original), sample(candidate), "before")
                }
                else
                {
                    let t = sample(candidate);
                    (sample(original), t, "after")
                };
                if i >= 2
                {
                    println!(
                        "{pattern},{k},{g},{},{},{},{first},{t0},{t1}",
                        source.len() * 8,
                        new.storage_bits() / 8,
                        i - 1
                    );
                }
            }
        }
    }
}
