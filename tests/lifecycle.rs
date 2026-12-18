use vulk::request::{Request, Status};

#[test]
fn r17_partial_prefill_then_corrected_draft() {
    let mut r = Request::new(17, vec![0; 100], 48).unwrap();
    let first = r.begin(1, 32).unwrap();
    assert!(r.begin(2, 1).is_err());
    assert!(r.commit(first, &[8], "", false).is_err());
    assert!(r.commit(first, &[], "", false).unwrap());
    assert_eq!(r.valid_kv(), 80);
    assert_eq!(r.pending_input(), None);
    let last = r.begin(2, 20).unwrap();
    assert!(!r.commit(first, &[], "", false).unwrap());
    assert!(r.commit(last, &[97], "", false).unwrap());
    assert_eq!(r.pending_input(), Some((100, 97)));
    assert_eq!(r.visible_bytes(), 0);
    let verify = r.begin(3, 4).unwrap();
    assert!(r.commit(verify, &[112, 88], "apX", false).unwrap());
    assert!(!r.commit(verify, &[112, 88], "apX", false).unwrap());
    assert_eq!(r.output(), &[97, 112, 88]);
    assert_eq!(r.pending_input(), Some((102, 88)));
    assert_eq!(r.visible_bytes(), 3);
    assert!(r.begin(3, 1).is_err());
    let plain = r.begin(4, 1).unwrap();
    assert!(r.commit(plain, &[5], "", true).unwrap());
    assert_eq!(r.status(), Status::Finished);
    assert_eq!(r.valid_kv(), 103);
    assert_eq!(r.pending_input(), None);
    assert!(!r.cancel());
    assert!(r.begin(5, 1).is_err());
}

#[test]
fn cancellation_failure_and_foreign_results_do_not_publish() {
    let mut a = Request::new(1, vec![32], 0).unwrap();
    let mut b = Request::new(2, vec![32], 0).unwrap();
    let one = a.begin(1, 1).unwrap();
    let two = b.begin(1, 1).unwrap();
    assert!(!a.commit(two, &[8], "x", false).unwrap());
    assert!(!a.fail(two));
    assert!(a.cancel());
    assert!(!a.cancel());
    assert!(!a.commit(one, &[8], "x", false).unwrap());
    assert!(b.fail(two));
    assert!(!b.fail(two));
    assert!(!b.commit(two, &[8], "x", false).unwrap());
    assert_eq!(a.status(), Status::Cancelled);
    assert_eq!(b.status(), Status::Failed);
    for r in [a, b] {
        assert!(r.output().is_empty());
        assert_eq!((r.valid_kv(), r.visible_bytes()), (0, 0));
    }
}

#[test]
fn invalid_work_is_rejected_before_state_changes() {
    assert!(Request::new(0, vec![], 0).is_err());
    assert!(Request::new(0, vec![0], 1).is_err());
    let mut r = Request::new(3, vec![0], 0).unwrap();
    assert!(r.begin(1, 0).is_err());
    assert!(r.begin(1, 2).is_err());
    let key = r.begin(1, 1).unwrap();
    assert!(r.commit(key, &[], "", false).is_err());
    assert!(r.commit(key, &[1, 2], "", false).is_err());
    assert!(r.commit(key, &[1], "é", false).unwrap());
    assert_eq!(r.visible_bytes(), 2);
    let key = r.begin(2, 1).unwrap();
    assert!(r.commit(key, &[3, 4], "", false).is_err());
    assert!(r.commit(key, &[3], "", false).unwrap());
    assert_eq!(r.pending_input(), Some((2, 3)));
}
