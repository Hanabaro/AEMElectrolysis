# AEMElectrolysis

Code for the paper

Beyond prediction accuracy: constrained data augmentation for data-efficient decision-making in AEM electrolysis

T. V. Doan, H. Baek, J.-I. Han, Z. Dong, J. Han, N. C. Park, Y. C. Lee, J. Kim

The code makes synthetic electrolysis experiments from pairs of measured ones, copying the discrete settings (membrane,
cathode type, catalyst, anode) from one parent, and replays experimental campaigns to count how many experiments are
needed to find a good cell.

- `preprocessing.py` cleans the voltage holds (Section 2.1)
- `augmentation.py` generators and feasibility checks (Sections 2.2, 2.3, 2.6)
- `campaign.py` models, selection strategies, campaigns (Sections 2.4, 2.5)
- `evaluation.py` statistics (Section 2.5)
- `example.py` test run with made-up data

## Running

```
pip install -r requirements.txt
python example.py
python campaign.py --samples samples.csv --settings settings.csv --voltage 1.8 --start 10
```

Columns of `samples.csv`: exp_id, step_id, time_s, voltage_V, current_mA_cm2 (one row per sample, step_id is the hold number).

Columns of `settings.csv`: exp_id, ptc_mg_cm2, flow_mL_min, membrane_um, urea_M, dry_cathode, nicofe_mg_cm2, anode_um.

For another system, change the discrete levels and the resolutions in `preprocessing.py`.

The experimental data cannot be shared (project and collaborator restrictions), so `example.py` runs on made-up numbers.

## License

MIT
