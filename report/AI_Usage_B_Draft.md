# AI Usage Declaration — Part B draft for team review

**AI tools used**  
ChatGPT (OpenAI) with Python execution.

**Purpose of use**  
Adapt the team's classification workflow to the strict dataset, troubleshoot the local Python environment, compare output tables and prepare report and slide drafts.

**Example prompts or requests**  
Paraphrased from Turkish: “Adapt my classification section to the larger dataset used by A and C.” “Help me run the training on my computer and check the results.”

**Code or text accepted from AI**  
The local experiment used an AI-assisted Python adaptation of the team benchmark and a Jupyter notebook. AI also generated audit scripts, plots, a separate ROC replication, report text, slides and speaker notes for review.

**Code or text substantially modified by the team**  
The B contributor configured and ran the notebook locally. No further substantive manual edits have been confirmed for this draft. Record any subsequent team revisions before submission.

**How the team verified correctness**  
The B contributor ran the strict workflow locally and checked the dimensions, folds, model count and missing results. AI-assisted checks recomputed all summary means and sample standard deviations from the 290 fold records, reconstructed confusion counts and compared 58 configurations with the team tables. The ROC curves use a separate five-fold rerun because the original files did not contain prediction scores.
