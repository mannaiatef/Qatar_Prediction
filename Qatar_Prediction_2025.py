import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
import xgboost as xgb



df = pd.read_csv("results.csv")

df = df[df["date"] >= "2000-01-01"]

df = df.rename(columns={
    "home_team": "home",
    "away_team": "away",
    "home_score": "home_goals",
    "away_score": "away_goals"
})

def get_result(row):
    if row.home_goals > row.away_goals: return 0   # Home win
    if row.home_goals < row.away_goals: return 2   # Away win
    return 1                                       # Draw

df["result"] = df.apply(get_result, axis=1)



def team_stats(team, date):
    last = df[((df["date"] < date) & ((df["home"] == team) | (df["away"] == team)))].tail(5)

    if len(last) == 0:
        return 0, 0, 0

    gf, ga, wins = [], [], 0
    for _, r in last.iterrows():
        if r["home"] == team:
            gf.append(r.home_goals)
            ga.append(r.away_goals)
            if r.home_goals > r.away_goals:
                wins += 1
        else:
            gf.append(r.away_goals)
            ga.append(r.home_goals)
            if r.away_goals > r.home_goals:
                wins += 1

    return np.mean(gf), np.mean(ga), wins / len(last)



rows = []
for _, r in df.iterrows():
    h = team_stats(r.home, r.date)
    a = team_stats(r.away, r.date)

    rows.append({
        "home_gf": h[0], "home_ga": h[1], "home_wr": h[2],
        "away_gf": a[0], "away_ga": a[1], "away_wr": a[2],
        "result": r.result
    })

feat = pd.DataFrame(rows).dropna()

X = feat.drop(columns=["result"])
y = feat["result"]



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, shuffle=False
)



model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss"
)

model.fit(X_train, y_train)

pred_probs = model.predict_proba(X_test)
preds = np.argmax(pred_probs, axis=1)

print("Accuracy:", accuracy_score(y_test, preds))
print("Log loss:", log_loss(y_test, pred_probs))


def predict_match(teamA, teamB):
    h = team_stats(teamA, "2099-01-01")  
    a = team_stats(teamB, "2099-01-01")

    X_new = pd.DataFrame([{
        "home_gf": h[0], "home_ga": h[1], "home_wr": h[2],
        "away_gf": a[0], "away_ga": a[1], "away_wr": a[2]
    }])

    probs = model.predict_proba(X_new)[0]
    return {
        "Home win ("+teamA+")": round(probs[0] * 100, 2),
        "Draw": round(probs[1] * 100, 2),
        "Away win ("+teamB+")": round(probs[2] * 100, 2)
    }



def get_winner_from_prediction(teamA, teamB):
    prediction = predict_match(teamA, teamB)

    home_win_key = "Home win (" + teamA + ")"
    away_win_key = "Away win (" + teamB + ")"

    outcomes = {
        home_win_key: prediction[home_win_key],
        "Draw": prediction["Draw"],
        away_win_key: prediction[away_win_key]
    }

    predicted_outcome = max(outcomes, key=outcomes.get)
    probability = outcomes[predicted_outcome]

    if "Home win" in predicted_outcome:
        winner = teamA
    elif "Away win" in predicted_outcome:
        winner = teamB
    else:
        winner = "No winner (Draw)"

    return (
        f"The predicted outcome is: {predicted_outcome} "
        f"(with {probability}% probability).\n"
        f"Based on the data, the predicted winner is: **{winner}**."
    )



print(get_winner_from_prediction("Tunisia", "syria"))
