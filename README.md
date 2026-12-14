# IVRT kinetic modelling, simulation and statistics (Python)

    pip install numpy scipy pandas matplotlib reportlab pillow
    python ivrt_kinetic_analysis.py --outdir results            # ~90 s; --mc-reps 150 --est-sims 1000 --units 12 --seed 42

Outputs in results/: IVRT_kinetic_report.pdf, data/*.csv (profiles, per-unit fits, model selection, comparison results,
estimator performance, operating characteristics), figures/*.png.
All data are simulated. To use real data, replace simulate_units() with your (units x time) release matrix.
