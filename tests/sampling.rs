use proptest::prelude::*;
use vulk::sampling::{GenerationConfig, reference};

fn cfg() -> GenerationConfig {
    GenerationConfig {
        temperature: 1.,
        logprobs: true,
        top_logprobs: 4,
        ..Default::default()
    }
}

#[test]
fn filtered_distribution_respects_ties_and_boundaries() {
    let mut c = cfg();
    c.top_p = 0.5;
    let logits = [0.; 4];
    let pick = |c: &GenerationConfig, u| reference(c, &logits, &[1; 4], &[], &[], u).unwrap();
    let r = pick(&c, 0.5);
    assert_eq!(r.id, 1);
    assert_eq!(r.top.len(), 2);
    assert!((r.logprob + 2f32.ln()).abs() < 1e-6);
    c.top_k = Some(2);
    assert_eq!(pick(&c, 0.95).id, 0);
    c.banned_tokens = vec![0];
    assert_eq!(pick(&c, 0.).id, 1);
    c.temperature = 0.;
    c.top_p = 1.;
    assert_eq!(pick(&c, 0.99).id, 1);
}
#[test]
fn penalties_and_errors() {
    let mut c = cfg();
    let pick = |ids: &[u32]| reference(&c, &[0., 1.], &[1, 1], &[1], ids, 0.5);
    assert_eq!(pick(&[1; 128]).unwrap(), pick(&[]).unwrap());
    assert!(pick(&[2]).is_err());
    c.repetition_penalty = 2.;
    c.frequency_penalty = 0.5;
    c.presence_penalty = 0.25;
    let r = reference(&c, &[4., 6., 2.5, -1.], &[1; 4], &[0, 3], &[1, 1], 0.).unwrap();
    assert_eq!(r.id, 2);
    assert_eq!(r.top.iter().map(|p| p.id).collect::<Vec<_>>(), [2, 0, 1, 3]);
    for bad in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
        assert!(reference(&c, &[bad, 1.], &[1, 1], &[], &[], 0.).is_err());
        assert_eq!(
            reference(&c, &[bad, 1.], &[0, 1], &[], &[], 0.).unwrap().id,
            1
        );
    }
    for (v, m, u) in [
        (vec![1.], vec![0], 0.),
        (vec![1.], vec![1], 1.),
        (vec![], vec![1], 0.),
    ] {
        assert!(reference(&c, &v, &m, &[], &[], u).is_err());
    }
}

#[test]
fn long_prompts_keep_the_generation_and_penalty_limits() {
    let mut c = GenerationConfig {
        max_new_tokens: 4096,
        repetition_penalty: 2.,
        frequency_penalty: 1.,
        ..Default::default()
    };
    let mut prompt = vec![0; 32768 - 4096];
    prompt[0] = 1;
    let output = vec![0; 4096];
    let pick = |prompt: &[u32], output: &[u32]| {
        reference(&c, &[8192., 4., 3.], &[1; 3], prompt, output, 0.)
    };
    assert_eq!(pick(&prompt, &output).unwrap().id, 2);
    assert!(pick(&prompt[..1], &[0; 4097]).is_err());
    prompt.push(0);
    assert!(pick(&prompt, &output).is_err());
    c.max_new_tokens = 4097;
    assert!(c.validate(&[1; 3]).is_err());
}

proptest! {
    #[test]
    fn normalized(
        logits in prop::collection::vec(-20f32..20., 2..=20),
        u in 0f32..1.,
        p in 0.01f32..=1.,
    ) {
        let mut c = cfg();
        c.top_p = p;
        c.top_logprobs = 20;
        c.banned_tokens.push(1);
        let r = reference(&c, &logits, &vec![1; logits.len()], &[], &[], u).unwrap();
        prop_assert_ne!(r.id, 1);
        prop_assert!((r.top.iter().map(|t| t.logprob.exp()).sum::<f32>() - 1.).abs() < 1e-5);
        prop_assert!(r.top.iter().any(|t| t.id == r.id));
    }
}

#[test]
fn validation_and_mass() {
    let c = cfg();
    for variant in [
        GenerationConfig {
            temperature: 1e-12,
            ..c.clone()
        },
        GenerationConfig {
            temperature: f32::NAN,
            ..c.clone()
        },
        GenerationConfig {
            top_p: 0.,
            ..c.clone()
        },
        GenerationConfig {
            top_k: Some(0),
            ..c.clone()
        },
        GenerationConfig {
            repetition_penalty: 0.,
            ..c.clone()
        },
        GenerationConfig {
            presence_penalty: 2.01,
            ..c.clone()
        },
        GenerationConfig {
            frequency_penalty: -3.,
            ..c.clone()
        },
        GenerationConfig {
            max_new_tokens: 0,
            ..c.clone()
        },
        GenerationConfig {
            logprobs: false,
            ..c.clone()
        },
        GenerationConfig {
            banned_tokens: vec![2],
            ..c.clone()
        },
        GenerationConfig {
            stop: vec![String::new()],
            ..c.clone()
        },
    ] {
        assert!(variant.validate(&[1, 1]).is_err());
    }
    let mut hits = [0; 2];
    for i in 0..10000 {
        let r = reference(
            &c,
            &[0., 3f32.ln()],
            &[1, 1],
            &[],
            &[],
            (i as f32 + 0.5) / 10000.,
        )
        .unwrap();
        hits[r.id as usize] += 1;
    }
    assert_eq!(hits, [2500, 7500]);
}
