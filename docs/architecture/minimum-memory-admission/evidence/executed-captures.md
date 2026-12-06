# Executed memory captures on main, by model, backend and tier

Generated 2026-12-05 from every JSON record under `docs/calibration/` and `docs/generated/memory-calibration-evidence.json` on `main` `f9dd64cb4f` whose `diagnostics.execution` is `executed` (426 records). Every memory-campaign branch on the remote is already merged into `main`, so this is the whole checked-in corpus. "Implemented measures" are the rungs the generated memory matrix (`docs/generated/memory-matrix.json`, `coverage`) lists as implemented or anchored for the model and backend. A combination counts as "fully optimized captured" when at least one capture engaged every implemented measure.

Totals: 293 combinations; 84 fully optimized captured; 147 not fully optimized; 62 not classified.

"Resident anchor captured" (added 2026-12-06, draft 0.4) means a capture with nothing but residency engaged, or, for an engine that stages every request (MLX `minimax_h3_image`), its staged capture. A Candle lane-default staged capture does not count. Of the 231 classified combinations: 54 have both anchors (44 of them engage no measure, so one capture is both; 10 are real pairs), 85 only the resident anchor, 30 only the optimized anchor, 62 neither.

| Model | Backend | Tier | Captures | Deepest composition captured | Implemented measures | Status | Resident anchor captured | Both anchors |
|---|---|---|---|---|---|---|---|---|
| bernini_image | candle | bf16 | 1 | resident | bounded_decode | not fully optimized | yes | no |
| bernini_image | candle | q4 | 1 | resident | bounded_decode | not fully optimized | yes | no |
| bernini_image | candle | q8 | 1 | resident | bounded_decode | not fully optimized | yes | no |
| bernini_image | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| bernini_image | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| bernini | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| bernini | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| chroma1_base | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_base | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_base | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_base | mlx | bf16 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_base | mlx | q4 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_base | mlx | q8 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_flash | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_flash | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_flash | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_flash | mlx | bf16 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_flash | mlx | q4 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_flash | mlx | q8 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_hd | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_hd | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_hd | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| chroma1_hd | mlx | bf16 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_hd | mlx | q4 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| chroma1_hd | mlx | q8 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_dev | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_dev | candle | q4 | 6 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| flux2_dev | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_dev | mlx | q4 | 5 | resident | staged_residency | not fully optimized | yes | no |
| flux2_dev | mlx | q8 | 5 | resident | staged_residency | not fully optimized | yes | no |
| flux2_klein_9b_kv | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b_kv | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b_kv | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b_kv | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_klein_9b_kv | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_klein_9b_kv | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_klein_9b | candle | bf16 | 2 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux2_klein_9b | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_klein_9b | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux2_klein_9b | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_dev | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux_dev | candle | q4 | 6 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| flux_dev | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux_dev | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_dev | mlx | q4 | 2 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_dev | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_schnell | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux_schnell | candle | q4 | 6 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| flux_schnell | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| flux_schnell | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_schnell | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| flux_schnell | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| ideogram_4_turbo | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4_turbo | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4_turbo | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4_turbo | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ideogram_4_turbo | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ideogram_4_turbo | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ideogram_4 | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4 | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4 | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| ideogram_4 | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ideogram_4 | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ideogram_4 | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| illustrious_xl_v1 | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| illustrious_xl_v1 | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| illustrious_xl_v1 | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| illustrious_xl_v2 | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| illustrious_xl_v2 | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| illustrious_xl_v2 | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| instantid_realvisxl | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| iris_3b_depth | candle | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| iris_3b_depth | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| iris_3b_restore | candle | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| iris_3b_restore | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| iris_3b | candle | bf16 | 1 | resident+staged_residency | bounded_attention, staged_residency | not fully optimized | no | no |
| iris_3b | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| kolors | mlx | bf16 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| kolors | mlx | q4 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| kolors | mlx | q8 | 1 | resident | bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_raw | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| krea_2_raw | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| krea_2_raw | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| krea_2_raw | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_raw | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_raw | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_turbo | candle | bf16 | 2 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| krea_2_turbo | candle | q4 | 1 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | no | no |
| krea_2_turbo | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| krea_2_turbo | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_turbo | mlx | q4 | 6 | bounded_decode+resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| krea_2_turbo | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| lens_turbo | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens_turbo | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens_turbo | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens_turbo | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| lens_turbo | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| lens_turbo | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| lens | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| lens | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| lens | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| lens | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| ltx_2_3 | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| ltx_2_3 | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| ltx_2_3 | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ltx_2_3 | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ltx_2_3 | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| ltx_2_5 | candle | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency | not fully optimized | yes | no |
| ltx_2_5 | candle | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency | not fully optimized | yes | no |
| ltx_2_5 | candle | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency | not fully optimized | yes | no |
| ltx_2_5 | mlx | bf16 | 7 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency | fully optimized captured | yes | yes |
| ltx_2_5 | mlx | q4 | 3 | bounded_attention+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency | not fully optimized | yes | no |
| ltx_2_5 | mlx | q8 | 4 | bounded_attention+bounded_decode+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency | not fully optimized | yes | no |
| mage_flow_base | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_base | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_base | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_base | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_base | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_base | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_base | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_base | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_base | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_base | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_base | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_base | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_turbo | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_turbo | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_turbo | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit_turbo | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_turbo | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit_turbo | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_edit | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_edit | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_turbo | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_turbo | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_turbo | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow_turbo | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_turbo | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow_turbo | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow | candle | bf16 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow | candle | q4 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow | candle | q8 | 1 | resident+staged_residency | ? | not classified (no matrix coverage row) | no | not classified |
| mage_flow | mlx | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| mage_flow | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3_image | candle | bf16 | 2 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | no | no |
| minimax_h3_image | candle | q4 | 3 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | no | no |
| minimax_h3_image | candle | q8 | 2 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | no | no |
| minimax_h3_image | mlx | bf16 | 2 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | yes | yes |
| minimax_h3_image | mlx | q4 | 3 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | yes | yes |
| minimax_h3_image | mlx | q8 | 2 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | staged_residency | fully optimized captured | yes | yes |
| minimax_h3_ref | candle | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3_ref | candle | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3_ref | candle | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3_ref | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3_ref | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3 | candle | bf16 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3 | candle | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3 | candle | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3 | mlx | q4 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| minimax_h3 | mlx | q8 | 1 | resident | ? | not classified (no matrix coverage row) | yes | not classified |
| pulid_flux_dev | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| pulid_flux_dev | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| pulid_flux_dev | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image_2_1_turbo | candle | bf16 | 1 | resident+staged_residency | bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_2_1_turbo | candle | q4 | 1 | resident+staged_residency | bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_2_1_turbo | candle | q8 | 1 | resident+staged_residency | bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_2_1_turbo | mlx | bf16 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_2_1_turbo | mlx | q4 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_2_1_turbo | mlx | q8 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_2_1 | mlx | bf16 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_2_1 | mlx | q4 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_2_1 | mlx | q8 | 1 | resident | bounded_decode, staged_residency | not fully optimized | yes | no |
| qwen_image_edit_2511_lightning | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511_lightning | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511_lightning | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511 | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511 | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511 | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image_edit_2511 | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| qwen_image_edit_2511 | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| qwen_image_edit_2511 | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| qwen_image | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| qwen_image | mlx | bf16 | 56 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| qwen_image | mlx | q4 | 9 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| qwen_image | mlx | q8 | 9 | bounded_attention+bounded_decode+bounded_transformer_residency+resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | fully optimized captured | yes | yes |
| realvisxl_lightning | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| realvisxl_lightning | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| realvisxl_lightning | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| realvisxl | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| realvisxl | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| realvisxl | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| sana_1600m | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| sana_1600m | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sana_1600m | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sana_1600m | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sana_sprint_1600m | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| sana_sprint_1600m | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sana_sprint_1600m | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sana_sprint_1600m | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| scail2_14b | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| scail2_14b | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sd3_5_large_turbo | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large_turbo | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large_turbo | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large_turbo | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_large_turbo | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_large_turbo | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_large | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_large | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_large | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_large | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_medium | candle | bf16 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_medium | candle | q4 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_medium | candle | q8 | 1 | resident+staged_residency | staged_residency | fully optimized captured | no | no |
| sd3_5_medium | mlx | bf16 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_medium | mlx | q4 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sd3_5_medium | mlx | q8 | 1 | resident | staged_residency | not fully optimized | yes | no |
| sdxl | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| sdxl | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| sdxl | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, staged_residency | not fully optimized | no | no |
| sensenova_u1_8b_fast | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_fast | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_fast | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_fast | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_fast | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_fast | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2_fast | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v2 | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3_fast | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b_infographic_v3 | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | candle | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | candle | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | mlx | q4 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| sensenova_u1_8b | mlx | q8 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| supra2_img | candle | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| supra2_img | mlx | bf16 | 1 | resident | (none) | fully optimized captured | yes | yes (one capture; no measures) |
| wan_2_2_t2v_14b | candle | q4 | 1 | resident+staged_residency | (none) | fully optimized captured | no | no |
| wan_2_2 | candle | bf16 | 1 | resident+staged_residency | (none) | fully optimized captured | no | no |
| wan_2_2 | candle | q4 | 1 | resident+staged_residency | (none) | fully optimized captured | no | no |
| wan_2_2 | candle | q8 | 1 | resident+staged_residency | (none) | fully optimized captured | no | no |
| z_image_edit | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_edit | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_edit | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_edit | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image_edit | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image_edit | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image_turbo | candle | bf16 | 2 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_turbo | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_turbo | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image_turbo | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image_turbo | mlx | q4 | 12 | bounded_attention+bounded_decode+bounded_transformer_residency+resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image_turbo | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image | candle | bf16 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image | candle | q4 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image | candle | q8 | 1 | resident+staged_residency | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | no | no |
| z_image | mlx | bf16 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image | mlx | q4 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
| z_image | mlx | q8 | 1 | resident | bounded_attention, bounded_decode, bounded_transformer_residency, staged_residency | not fully optimized | yes | no |
