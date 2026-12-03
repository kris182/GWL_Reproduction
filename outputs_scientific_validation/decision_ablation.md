# Decision ablation

Risk-only sends LOW to Continue Normal Pumping, MODERATE to Cautious Monitoring and all HIGH to Collect More Data. The reconstructed reliability rule may instead send qualifying HIGH samples to Delay Pumping Decision. OOD override is deliberately reported as a separate intervention.

{
  "denominator_test_samples": 618,
  "reliability_informed_changes": 195,
  "reliability_informed_change_pct": 31.55339805825243,
  "ood_override_changes_separate_experiment": 128,
  "ood_override_change_pct": 20.711974110032365,
  "rule_status": "RECONSTRUCTED from paper prose; original rule source unavailable"
}