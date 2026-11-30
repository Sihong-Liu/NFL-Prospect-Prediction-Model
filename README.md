# NFL Prospect Prediction Model
Step 1: Decide what "successful" means. The computer needs a clear yes/no answer for every past player. A simple rule: a player is "successful" if he was a starter for 3 or more seasons, or made at least one Pro Bowl. This is your job. I tested this rule on your data, and about 12–23% of players count as successful depending on position, which is a sensible amount.

Step 2: Decide what the computer gets to look at. It should only see things a team knows before the draft: height, weight, combine results (40-yard dash, bench press, jumps) and college stats. It must not see NFL stats like Pro Bowls or games played. Those are the answers, so letting it see them would be cheating.

Step 3: Clean the data. This was Sarah's job, so someone else needs to take it over. In practice it means:

Open the file in Python. It uses semicolons instead of commas, so load it with pd.read_csv('nfl_draft_dataset.csv', sep=';').
Delete the three nearly empty columns: Wonderlic, 3-cone and 60-yard shuttle.
Fill in blank values so the computer doesn't crash on them.

Step 4: Split the players into groups by draft year.

Practice group (drafted 1987–2014): the computer learns from these.
Exam group (drafted 2018–2019): the computer has never seen these. You test it on them at the end, like a final exam.
Prospects (drafted 2020 and later): their careers are too short to grade yet, so you just let the computer rank them.

Step 5: Set up the "real scouts" score to compare against. Draft position is the scouts' opinion: a 1st overall pick is who scouts thought was best. Your computer's guesses get compared against that.

Step 6: Train the computer. Use a Python library called scikit-learn and try two methods:

Logistic regression: a simple method that gives each stat a weight, so you can see how much it matters.
Gradient boosting: a stronger method that's harder to explain.

Each one is about 5 lines of code.

Step 7: Give it the exam. Have each method guess which 2018–2019 players became successful, then score how often it was right compared with draft position.

Step 8: Find out which stats mattered most. Look at the weights from the simple method for each position. For example, does the 40-yard dash matter more for receivers than for linemen?

Step 9: Make charts. One chart comparing the computer to the scouts, and one showing the most important stats for each position.

Step 10: Write the report and clean up GitHub. Explain each step above, show the charts, and list what didn't work. Add a README that explains how to run the code.
