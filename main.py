import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

#  Database of all football clubs last statistics from the official UCL page
data = {
    'team': [
        'Arsenal', 'Bayern Munich', 'Manchester City', 'Real Madrid',
        'Liverpool', 'Inter Milan', 'Barcelona', 'PSG',
        'Atletico Madrid', 'Bayer Leverkusen'
    ],
    'points': [24, 21, 19, 20, 18, 17, 16, 15, 14, 13],
    'goal_difference': [19, 14, 10, 13, 12, 9, 8, 11, 7, 5],
    'wins': [8, 7, 6, 6, 6, 5, 5, 5, 4, 4],
    'draws': [0, 0, 1, 2, 0, 2, 1, 0, 2, 1],
    'losses': [0, 1, 1, 0, 2, 1, 2, 3, 2, 3],
    'is_finalist': [1, 0, 0, 0, 0, 0, 0, 1, 0, 0]
}

df = pd.DataFrame(data)

# feature engineering
# Adding custom metrics to help the model distinguish between teams

X = df[['points', 'goal_difference', 'wins', 'draws', 'losses']]
y = df['is_finalist']

# model training
# Using Random Forest to determine weights of importance
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# arsenal vs pdg
finalists_data = pd.DataFrame({
    'team': ['Arsenal', 'PSG'],
    'points': [24, 15],
    'goal_difference': [19, 11],
    'wins': [8, 5],
    'draws': [0, 0],
    'losses': [0, 3]
})

# calculate winning probabilities
probs = model.predict_proba(finalists_data[['points', 'goal_difference', 'wins', 'draws', 'losses']])[:, 1]
finalists_data['win_probability'] = (probs / probs.sum()) # Normalized for a head-to-head

print("UCL 2026 FINAL PREDICTION")
for index, row in finalists_data.iterrows():
    print(f"{row['team']}: {row['win_probability']*100:.1f}% chance of winning")

winner = finalists_data.iloc[finalists_data['win_probability'].idxmax()]['team']
print(f"\nPredicted Trophy Winner: {winner}")

# 6. VISUALIZATION
plt.figure(figsize=(10, 6))
colors = ['#EF0107', '#004170'] # Arsenal Red, PSG Blue
bars = plt.bar(finalists_data['team'], finalists_data['win_probability'] * 100, color=colors)

plt.xlabel('Finalists', fontweight='bold')
plt.ylabel('Probability of Winning (%)', fontweight='bold')
plt.title('UCL 2026 Final Prediction: Arsenal vs PSG', fontsize=14)
plt.ylim(0, 100)

# Add data labels
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
