# Judge calibration: heuristic

- Labelled claims: 18
- Agreement with humans: 61.1%
- Cohen's kappa: 0.203
- Of claims the judge flagged as unsupported, share humans agree with: 0.571
- Of claims humans marked unsupported, share the judge caught: 0.500

## Confusion

|  | Judge: supported | Judge: unsupported |
| --- | --- | --- |
| Human: supported | 7 | 3 |
| Human: unsupported | 4 | 4 |

## Disagreements

| Id | Claim | Human | Judge | Judge's reason |
| --- | --- | --- | --- | --- |
| c04 | Your notes are deleted when the plan ends. | unsupported | supported | supported by: 'Your notes stay available in read-only mode after the plan ends.' |
| c05 | After you cancel, your notes remain readable but cannot be edited. | supported | unsupported | only 20% of claim terms in context; closest: 'To cancel a subscription, open Settings, choose Billing, and select Cancel plan.' |
| c07 | Sync keeps working while a device is offline. | unsupported | supported | supported by: 'Sync pauses while a device is offline and resumes once it reconnects.' |
| c14 | Pro accounts can share up to 3 notebooks. | unsupported | supported | supported by: 'Free accounts can share up to 3 notebooks.' |
| c15 | Pro accounts include 2 gigabytes of storage. | unsupported | supported | supported by: 'Free accounts include 2 gigabytes of storage.' |
| c16 | Paid subscribers get 100 GB of space. | supported | unsupported | only 20% of claim terms in context; closest: 'Pro accounts include 100 gigabytes.' |
| c18 | Owners are able to take away someone's access whenever they like. | supported | unsupported | only 25% of claim terms in context; closest: 'Owners can revoke access at any time from the Share dialog.' |
