# Extra analysis ideas you can mention in the paper

This project already includes enough stats for a solid undergraduate research paper.

You can discuss:

1. **Mean and standard deviation across seeds**
   - Shows stability of Cleanlab under different random corruption patterns.

2. **95% bootstrap confidence intervals**
   - Makes the results look more rigorous.

3. **Trend slope vs noise**
   - Negative slope means performance drops as label noise increases.

4. **Relative performance drop from 5% to 25% noise**
   - Useful for the discussion section.

5. **Cleanlab vs baseline**
   - Baseline = flag examples where predicted label differs from given label.
   - This gives you a comparison point, not just a single-method paper.

6. **ROC-AUC and Average Precision**
   - These evaluate how well the suspiciousness score ranks mislabeled examples.

7. **Self-confidence gap**
   - If corrupted labels have lower self-confidence than clean labels, that supports the idea that Cleanlab's scoring is meaningful.

This adds enough depth to make the project feel less like a toy experiment.
