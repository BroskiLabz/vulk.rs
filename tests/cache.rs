use vulk::model::{Config, KvFootprint, KvLayout, KvPrecision};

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
            4097, 8192, 16384, 32768,
        ] {
            let cache = KvLayout::new(&config, n).unwrap();
            assert_eq!(cache.bytes(), n.next_multiple_of(16) * per_token);
            assert_eq!(cache.range(0, n).unwrap(), 0..n * width);
            assert!(cache.range(n, 1).is_err());
        }
        for invalid in [0, 32769, usize::MAX] {
            assert!(KvLayout::new(&config, invalid).is_err());
        }
    }
}

#[test]
fn precision_and_stage_footprints_include_scale_storage() {
    let c = Config::parse(include_bytes!("fixtures/3B.json")).unwrap();
    let int8 = "int8".parse::<KvPrecision>().unwrap();
    assert_eq!(int8, KvPrecision::Int8);
    let balanced = "int8-balanced".parse::<KvPrecision>().unwrap();
    assert_eq!(balanced.to_string(), "int8-balanced");
    assert_eq!(
        "fp16".parse::<KvPrecision>().unwrap(),
        KvPrecision::default()
    );
    assert!("int4".parse::<KvPrecision>().is_err());
    for (format, payload, scales) in [
        (KvPrecision::Fp16, 589824, 0),
        (int8, 294912, 4608),
        (balanced, 303104, 4480),
    ] {
        let page = |layers, pages| KvFootprint::new(&c, format, layers, pages);
        let full = page(c.layers(), 1).unwrap();
        assert_eq!((full.payload(), full.scales()), (payload, scales));
        assert_eq!(
            full.bytes(),
            page(17, 1).unwrap().bytes()
                + KvFootprint::for_layers(&c, format, 17..36, 1)
                    .unwrap()
                    .bytes()
        );
        for range in [17..17, 1..37] {
            assert!(KvFootprint::for_layers(&c, format, range, 1).is_err());
        }
        let long = KvLayout::with_precision(&c, 32767, format).unwrap();
        assert_eq!(long.bytes(), full.bytes() * 2048);
        for (layers, pages) in [(0, 1), (37, 1), (36, 0), (36, usize::MAX)] {
            assert!(page(layers, pages).is_err());
        }
    }
}

#[test]
fn metadata_cannot_extend_the_validated_window() {
    let mut json: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/SmolLM2.json")).unwrap();
    for (declared, allowed) in [(65536, 8192), (8192, 8192), (511, 511)] {
        json["max_position_embeddings"] = declared.into();
        let cfg = Config::parse(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert!(KvLayout::new(&cfg, allowed).is_ok());
        assert!(KvLayout::new(&cfg, allowed + 1).is_err());
    }
}
