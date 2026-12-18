# What a replay establishes

## Score contract

A `wmtrace/1` JSON object has `rows` of shape (B+1) × n. The first is the candidate. Every other row contains the same additive evidence computed under an independently sampled matched reference key. An entry is a finite number, or `null` for an unavailable position. All rows must share a mask.

- `center` and `scale` are finite, with positive scale. Defaults are 0 and 1. For green membership use γ and √(γ(1−γ)). Scores need no normal approximation.
- `name` identifies an adapter. `pieces` optionally holds one display string per token. Without it, the viewer labels positions by index. `repeats` optionally holds a Boolean vector marking all occurrences of an n-gram after its first occurrence in the document. Deduplication drops those tokens before every scan, including when an earlier occurrence lies outside the window.
- `metadata` is user-supplied JSON. Record the key law, tokenizer and model revisions, adapter version, prompt handling, preprocessing and generation settings as appropriate. The browser adds `metadata.replay_plan` containing widths and the deduplication flag. `run(t)` and `wmtrace replay` honor this choice. `run(t, plan)` overrides it. Programmatic callers should archive the returned plan with the input.
- Browser exports contain scores and any display pieces. `capture` omits raw IDs and keys, but scores, repeated patterns and metadata can expose sensitive information. Review before sharing. A Python-normalized SHA-256 checksum identifies the input and may change after numeric reserialization. It is neither a signature nor a proof of correct execution.

## Search and rank

Use zero-based, half-open windows [a,b) at stride 1 for each requested width shorter than n, and include the full document once. Context is computed once on the original document. A window selects contributions without reinitializing the detector. Skip empty windows. For m retained positions, the statistic is

\[
s_b(W)=\frac{\sum_{i\in W\ \mathrm{retained}} x_{bi}-m\,\mathrm{center}}
{\mathrm{scale}\sqrt m},\qquad T_b=\max_W s_b(W).
\]

Here b indexes a key. Peak ties favor smaller widths, then earlier starts. The reported upper-tail rank is

\[
p=\frac{1+\sum_{b=1}^B {\bf 1}\{T_b\ge T_0\}}{B+1}.
\]

Conditional on the text and key-independent design, if all rows are exchangeable under the null then so are their maxima. Conditional on the unordered multiset, the candidate has uniform index among the B+1 positions. At most ⌊α(B+1)⌋ positions can have a weak upper-tail rank at most α. Ties use the least favorable rank in each tied block. This proves super-uniformity without independent windows or tokens.

The argument covers only the declared search. Changing plans after inspecting the candidate, selecting a favorable key, choosing a document because it scored highly or taking the best of several unreported analyses breaks the justification. If the null text depends on the candidate key, exchangeability must be justified separately. Nothing in this proof controls a particular deployed key's conditional error. See [Kuditipudi et al.](https://arxiv.org/abs/2307.15593) for related randomization detection and [Dao et al.](https://arxiv.org/abs/2611.41706) for deployment considerations.

`winner_only_rank` compares controls at the candidate's chosen coordinates. It is a diagnostic subject to selection bias. `whole_rank` is the rank of the full text alone. `search_rank` uses each row's own peak. The interval of the winner is exploratory and has no coverage guarantee. The rank floor is 1/(B+1). Never report zero or extrapolate to a smaller tail probability.

## Fixed-key calibration

A different experiment keeps the key and the scoring rule fixed. Evaluate an identical document-level statistic on n exchangeable negative calibration documents and one future null document. Set k = ⌊α(n+1)⌋. For k ≥ 1, reject if the new statistic strictly exceeds the k-th largest calibration value. This is exactly the same weak-tail rank comparison with documents replacing keys. `rank_threshold` returns the next larger representable float so the inclusive audit comparator implements the strict inequality. If k = 0 the helper fails explicitly. Use the full-precision number, not a rounded display.

The rank guarantee is marginal over calibration and future samples, conditional on the independently fixed detector. A particular calibration set can yield a higher conditional error. Evaluate the deployed rule on independent data using [the fixed-key audit](risk.md).

## Scope and cost

Capture stores O(Bn) scores. A replay uses prefix sums and O((B+1)nL) time for L widths. The browser replays small traces in memory on the main thread. For large corpora or very small target FPRs, store an appropriate full-document score per example and audit that table. Document-only, alignment and neural verdicts without additive contributions should enter through `audit_scores`. Changing a tokenizer or a context-dependent input generally requires rescoring.

The bundled splice experiment covers one static cut and all 129 prefix lengths. The pair was generated using a fixed public key. Its 999 controls use a deterministic seed for reproducibility. The displayed ranks illustrate the computation only. Original IDs at the two new seams determine the exact bigram scores. A display-only space separates the inserted text from its predecessor. No new token represents that space.
