# Decisions and evidence
Fictional policy written for this project. It is not any real company's policy.

## P1 Decision options
Approve when the evidence is consistent with the cardholder's normal behaviour. Block when at least two independent signals point to fraud. Escalate to a human reviewer when the signals conflict, or when one strong signal stands alone.

## P2 Role of the risk score
The risk score orders the queue. It is one signal and never justifies a block by itself. A high score with ordinary behaviour should be escalated or approved, with the reason stated.

## P3 Cost of errors
A missed fraud costs the full amount. Blocking a genuine customer costs goodwill. A review costs analyst time. For small amounts with weak evidence prefer approve; for large amounts with mixed evidence prefer escalate.

## P4 Thin history
A card with fewer than three earlier transactions has no reliable baseline. A lack of history is not evidence of fraud. Look at the device and contact links instead.
