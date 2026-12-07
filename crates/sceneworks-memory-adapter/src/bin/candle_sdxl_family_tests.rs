use super::*;

// CI_IMPACT: pure strings and injected monotonic clock; no process, model or device execution.
#[test]
fn sdxl_endpoint_device_binding_requires_one_physical_index_and_canonical_uuid() {
    let uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
    for index in ["0", "1"] {
        assert!(validate_sdxl_endpoint_binding(index, index, uuid).is_ok());
    }
    for (visible, physical, expected) in [
        ("0", "1", uuid),
        ("1", "0", uuid),
        ("0,1", "0", uuid),
        ("2", "2", uuid),
        ("1", "1", "GPU-other"),
        ("1", "1", "1"),
        ("1", "1", "GPU-e4b799317be6-f216-460a-f5405cfafffe"),
    ] {
        assert!(validate_sdxl_endpoint_binding(visible, physical, expected).is_err());
    }
}

fn fake_sdxl_idle(rows: &[&str]) -> (Result<Vec<u64>, String>, usize) {
    let clock = std::cell::Cell::new(Duration::ZERO);
    let calls = std::cell::Cell::new(0usize);
    let result = wait_for_sdxl_idle(
        |remaining| {
            assert!(remaining > Duration::ZERO && remaining <= Duration::from_secs(5));
            let index = calls.get();
            calls.set(index + 1);
            Ok(rows[index.min(rows.len() - 1)].to_owned())
        },
        || clock.get(),
        |duration| clock.set(clock.get() + duration),
    );
    (result, calls.get())
}

#[test]
fn sdxl_endpoint_idle_wait_accepts_counter_decay_and_resets_memory_stability() {
    let (idle, calls) = fake_sdxl_idle(&["2048,96000,0,0"]);
    assert_eq!(idle.unwrap(), vec![2048; 5]);
    assert_eq!(calls, 5);
    let (shared, calls) = fake_sdxl_idle(&["31000,60000,12,9"]);
    assert_eq!(shared.unwrap(), vec![31000; 5]);
    assert_eq!(calls, 5);
    let (decay, calls) = fake_sdxl_idle(&["2048,96000,95,1", "2048,96000,31,1", "2048,96000,30,0"]);
    assert_eq!(decay.unwrap(), vec![2048; 5]);
    assert_eq!(calls, 7);
    let (drift, calls) = fake_sdxl_idle(&["2048,96000,0,0", "2176,96000,0,0"]);
    assert_eq!(drift.unwrap(), vec![2176; 5]);
    assert_eq!(calls, 6);
}

#[test]
fn sdxl_endpoint_idle_wait_rejects_invalid_telemetry_and_times_out_with_samples() {
    for invalid in [
        "2048,96000,0",
        "2048,96000,NaN,0",
        "2048,96000,101,0",
        "2048,96000,0,101",
        "-1,96000,0,0",
    ] {
        let (result, calls) = fake_sdxl_idle(&[invalid]);
        let error = result.unwrap_err();
        assert!(error.contains("invalid activity telemetry") && error.contains(invalid));
        assert_eq!(calls, 1);
    }
    let polls = (SDXL_ADMISSION_WAIT.as_millis() / 200) as usize;
    let unstable: Vec<_> = (0..polls)
        .map(|index| {
            if index % 2 == 0 {
                "2048,96000,0,0"
            } else {
                "2176,96000,0,0"
            }
        })
        .collect();
    for rows in [vec!["2048,96000,31,1"], vec!["2048,15000,0,0"], unstable] {
        let (result, calls) = fake_sdxl_idle(&rows);
        let error = result.unwrap_err();
        assert!(error.contains("within 600s") && error.contains(rows[rows.len() - 1]));
        assert_eq!(calls, polls);
    }
    let clock = std::cell::Cell::new(Duration::ZERO);
    let calls = std::cell::Cell::new(0usize);
    let late = wait_for_sdxl_idle(
        |_| {
            calls.set(calls.get() + 1);
            if calls.get() == 5 {
                clock.set(SDXL_ADMISSION_WAIT + Duration::from_secs(1));
            }
            Ok("2048,96000,0,0".to_owned())
        },
        || clock.get(),
        |duration| clock.set(clock.get() + duration),
    );
    assert!(late.unwrap_err().contains("within 600s"));
}
