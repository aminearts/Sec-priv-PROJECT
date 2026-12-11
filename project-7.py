"""
Project 7: Centralized vs Federated Learning, data-flow comparison.
All data is synthetic (fake). Nothing is sent over a network: "sending" is
simulated by counting the numbers that would travel.
"""
import numpy as np

SEED = 42
LR = 0.5                 # learning rate: size of each nudge to the weights
BYTES_PER_NUMBER = 8     # one float64 number = 8 bytes
N_WEIGHTS = 5            # 4 features + 1 constant (bias)

# fixed constants used to scale the columns (age, glucose, bmi, blood pressure)
MEAN = np.array([50, 110, 28, 125])
STD = np.array([12, 25, 5, 15])


# ---------------------------------------------------------------- data
def make_hospital(rng, n, shift=0.0):
    """Fake patients: columns = age, glucose, bmi, blood pressure.
    'shift' makes each hospital's patients slightly different."""
    age = rng.normal(50 + shift, 12, n)
    glucose = rng.normal(110 + 2 * shift, 25, n)
    bmi = rng.normal(28, 5, n)
    bp = rng.normal(125, 15, n)
    X = np.column_stack([age, glucose, bmi, bp])
    # hidden "true" rule used only to create the fake diabetic yes/no labels
    secret_score = (0.03 * (age - 50) + 0.05 * (glucose - 110)
                    + 0.08 * (bmi - 28) + 0.01 * (bp - 125))
    p = 1 / (1 + np.exp(-secret_score))
    y = (rng.random(n) < p).astype(float)    # 1 = diabetic, 0 = not
    return X, y


# --------------------------------------------------------------- model
def sigmoid(z):
    """Squashes any score into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-z))


def add_bias(X):
    """Scale the columns, then add a column of 1s (for the constant weight)."""
    Xs = (X - MEAN) / STD
    return np.column_stack([Xs, np.ones(len(Xs))])


def train(X, y, w, steps):
    """Training (gradient descent): repeat 'steps' times:
    guess -> measure mistakes -> nudge the weights to reduce them."""
    Xb = add_bias(X)
    for _ in range(steps):
        p = sigmoid(Xb @ w)                  # current guesses (0..1)
        gradient = Xb.T @ (p - y) / len(y)   # direction of the mistakes
        w = w - LR * gradient                # one nudge
    return w


def accuracy(X, y, w):
    """Fraction of patients whose diabetic/not-diabetic guess is correct."""
    guesses = sigmoid(add_bias(X) @ w) > 0.5
    return (guesses == y).mean()


# ---------------------------------------------------------- experiment
def run_experiment(n_patients, rounds, local_steps, verbose=False):
    rng = np.random.default_rng(SEED)
    shifts = [-5, 0, 5]                      # 3 hospitals, slightly different
    hospitals = [make_hospital(rng, n_patients, s) for s in shifts]
    tests = [make_hospital(rng, 500, s) for s in shifts]
    X_test = np.vstack([t[0] for t in tests])
    y_test = np.concatenate([t[1] for t in tests])

    # ---- Way 1: centralized ----
    # every hospital sends its whole dataset (features + label) once
    central_numbers = sum(X.size + y.size for X, y in hospitals)
    X_all = np.vstack([h[0] for h in hospitals])
    y_all = np.concatenate([h[1] for h in hospitals])
    w_central = train(X_all, y_all, np.zeros(N_WEIGHTS), rounds * local_steps)

    # ---- Way 2: federated ----
    w_global = np.zeros(N_WEIGHTS)
    fed_numbers = 0
    history = []
    for r in range(rounds):
        local_weights = []
        for X, y in hospitals:
            fed_numbers += len(w_global)                    # server -> hospital
            w_local = train(X, y, w_global.copy(), local_steps)
            fed_numbers += len(w_local)                     # hospital -> server
            local_weights.append(w_local)
        w_global = np.mean(local_weights, axis=0)           # aggregation
        history.append(accuracy(X_test, y_test, w_global))
        if verbose:
            print(f"  Round {r + 1:3d}: global accuracy = {history[-1]:.3f}")

    return {
        "central_numbers": central_numbers,
        "fed_numbers": fed_numbers,
        "acc_central": accuracy(X_test, y_test, w_central),
        "acc_fed": history[-1],
    }


def print_table(title, res):
    c, f = res["central_numbers"], res["fed_numbers"]
    print("\n" + title)
    print("=" * 62)
    print(f"{'':36}{'Centralized':>13}{'Federated':>13}")
    print("-" * 62)
    print(f"{'Raw patient data leaves hospitals?':36}{'Yes':>13}{'No':>13}")
    print(f"{'Numbers transferred':36}{c:>13,}{f:>13,}")
    print(f"{'Bytes transferred':36}{c * BYTES_PER_NUMBER:>13,}{f * BYTES_PER_NUMBER:>13,}")
    print(f"{'Accuracy on test patients':36}{res['acc_central']:>13.1%}{res['acc_fed']:>13.1%}")
    print("=" * 62)
    winner = "Federated" if f < c else "Centralized"
    print(f"-> {winner} transferred fewer numbers in this scenario.")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    # Scenario 1: big datasets, few rounds (federated is cheaper)
    print("Scenario 1: 3 hospitals x 1000 patients, 10 rounds, 20 local steps")
    r1 = run_experiment(n_patients=1000, rounds=10, local_steps=20, verbose=True)
    print_table("RESULTS - Scenario 1", r1)

    # Scenario 2: tiny datasets, many rounds (federated costs MORE)
    print("\nScenario 2: 3 hospitals x 10 patients, 100 rounds, 20 local steps")
    r2 = run_experiment(n_patients=10, rounds=100, local_steps=20)
    print_table("RESULTS - Scenario 2", r2)

    # Scenario 3: effect of LOCAL_STEPS (10 rounds, 1000 patients)
    print("\nScenario 3: effect of local steps (10 rounds, 1000 patients/hospital)")
    print(f"{'local steps':>12}{'fed accuracy':>15}{'central accuracy':>19}{'fed numbers':>14}")
    for ls in [1, 5, 20, 100]:
        r = run_experiment(n_patients=1000, rounds=10, local_steps=ls)
        print(f"{ls:>12}{r['acc_fed']:>15.1%}{r['acc_central']:>19.1%}{r['fed_numbers']:>14,}")

    print("\nLIMITATIONS")
    print("- Transfer is simulated by counting numbers, not real network traffic.")
    print("- Data is synthetic; real hospital data is messier.")
    print("- Model is tiny (5 weights); larger models change the cost balance.")
    print("- No privacy attacks, encryption or differential privacy are modeled.")
    print("- Results come from one random seed; repeat runs for reliability.")
