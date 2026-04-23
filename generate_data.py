import numpy as np
import pandas as pd
import os

# make input folder if not exists
os.makedirs("input", exist_ok=True)

np.random.seed(42)

# ---------------------------
# Helper function
# ---------------------------
def create_features(n_rows, include_target=True):

    malign_penalty = np.random.uniform(0.3, 4.5, n_rows)
    err_malign = np.random.uniform(0.04, 0.5, n_rows)
    damage_size = np.random.uniform(12, 55, n_rows)
    damage_ratio = np.random.uniform(0.15, 0.8, n_rows)
    malign_ratio = np.random.uniform(0.3, 0.9, n_rows)
    std_dev_malign = np.random.uniform(0.12, 0.55, n_rows)
    mass_npea = np.random.uniform(30, 75, n_rows)
    exposed_area = np.random.uniform(6, 32, n_rows)

    data = pd.DataFrame({
        "malign_penalty": malign_penalty,
        "err_malign": err_malign,
        "damage_size": damage_size,
        "damage_ratio": damage_ratio,
        "malign_ratio": malign_ratio,
        "std_dev_malign": std_dev_malign,
        "mass_npea": mass_npea,
        "exposed_area": exposed_area,
    })

    # create realistic tumor_size target
    if include_target:
        tumor_size = (
            0.4 * damage_size +
            12 * damage_ratio +
            8 * malign_ratio +
            0.2 * mass_npea +
            np.random.normal(0, 2, n_rows)
        )
        data["tumor_size"] = tumor_size.clip(5, 80)

    return data


# ---------------------------
# TRAIN DATA (500 rows)
# ---------------------------
train_df = create_features(500, include_target=True)
train_df.to_csv("input/train.csv", index=False)

# ---------------------------
# TEST DATA (200 rows)
# ---------------------------
test_df = create_features(200, include_target=False)
test_df.to_csv("input/test.csv", index=False)

# ---------------------------
# SAMPLE SUBMISSION
# ---------------------------
submission = pd.DataFrame({
    "id": range(200),
    "tumor_size": np.zeros(200)
})
submission.to_csv("input/sample_submission.csv", index=False)

print("Synthetic dataset successfully created!")