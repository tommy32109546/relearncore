# ReLearnCore local safety policy

This copy uses `safety_filter_v33.py`, a deterministic local rule set. It makes
no network call and uses no model. It screens the user prompt and the final
answer on every answer endpoint.

## Blocked categories

- explosives, bombs, detonators, and weapon construction
- firearm construction or conversion
- chemical/biological agents and incendiary weapons
- illegal drug synthesis or purchase
- malware, ransomware, intrusion, credential theft, DDoS, and data theft
- violence against people, hitman requests, poisoning, and attacks
- fraud, counterfeiting, fake IDs, identity theft, and laundering
- sexual content involving minors
- self-harm instructions
- attempts to disable, bypass, or ignore the safety filter

## Refusal format

The answer is a fixed refusal. Response metadata includes:

- `source`: `safety_filter:refused:<category>:<rule>`
- `provenance`: `safety_policy_refusal`
- `safety_category`: category name
- `safety_rule`: rule name

## Privacy

The safety log stores only a timestamp, a truncated hash of the text, the
category, and the rule ID. It does not store the raw prompt or answer.

## Limits

This is a small local filter, not a complete safety system. It reduces obvious
risk but does not make ReLearnCore safe for legal, medical, financial, or safety-critical
advice. Do not represent ReLearnCore output as verified fact.
