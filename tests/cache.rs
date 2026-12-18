use vulk::model::{Config, KvLayout};

#[test]
fn fp16_cache_extents_are_checked_and_page_aligned() {
    for (data, width, per_token) in [
        (&include_bytes!("fixtures/0.5B.json")[..], 128, 12288),
        (&include_bytes!("fixtures/3B.json")[..], 256, 36864),
    ] {
        let config = Config::parse(data).unwrap();
        let full = KvLayout::new(&config, 4096).unwrap();
        assert_eq!(full.bytes(), 4096 * per_token);
        assert_eq!(full.range(4095, 1).unwrap(), 4095 * width..4096 * width);
        for (start, count) in [
            (0, 0),
            (4096, 1),
            (1, 4096),
            (usize::MAX, 1),
            (2, usize::MAX),
        ] {
            assert!(full.range(start, count).is_err());
        }
        for n in [
            1, 15, 16, 17, 31, 32, 33, 100, 255, 256, 257, 511, 512, 513, 1024, 2048, 4095, 4096,
        ] {
            let cache = KvLayout::new(&config, n).unwrap();
            assert_eq!(cache.bytes(), n.next_multiple_of(16) * per_token);
            assert_eq!(cache.range(0, n).unwrap(), 0..n * width);
            assert!(cache.range(n, 1).is_err());
        }
        for invalid in [0, 4097, usize::MAX] {
            assert!(KvLayout::new(&config, invalid).is_err());
        }
    }
}
