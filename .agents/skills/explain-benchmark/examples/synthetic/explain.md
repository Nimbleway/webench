# Why the arms differ: Example benchmark (invented data), 10 invented questions

Sections 1 and 2 are measured differences between arms that answered the same questions. Section 3 counts and section 4 adds up what the traces recorded. Section 5 only observes: it doesn't show that a tool or provider caused a better or worse answer. Higher quality, lower cost and faster answers are each a win.

## In short

- router vs direct, 60 s. **Worse:** total cost, model cost, response time. **No clear difference:** quality (0-100), web cost. Total cost +$0.0374 per answer: web +$0.0030, model +$0.0344.
- router vs direct, 300 s. **Worse:** total cost, model cost, response time. **No clear difference:** quality (0-100), web cost. Total cost +$0.0430 per answer: web +$0.0024, model +$0.0407.
- router vs direct, 300 s, asked twice. **Worse:** total cost, model cost, response time. **No clear difference:** quality (0-100), web cost. Total cost +$0.0278 per answer: web +$0.0035, model +$0.0243.
- router vs router-acme, 60 s. **Worse:** model cost, response time. **No clear difference:** quality (0-100), total cost, web cost. Total cost +$0.0097 per answer: web -$0.0024, model +$0.0122.
- **Warning: router, 300 s logged 7 of 117 calls at $0 though their price isn't known.** Its web and total cost are at least what is shown, so its cost differences may be wrong too.

## 1. Results

| Arm | Condition | Answers | Failed | Timed out | Quality (0-100) | Total cost | Web cost | Model cost | Median time | p90 time | Web calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 60 s | 20 | 0 | 1 | 84.4 | $0.0400 | $0.0140 | $0.0260 | 17.5 s | 24.1 s | 2.5 |
| router | 60 s | 20 | 0 | 0 | 84.4 | $0.0773 | $0.0169 | $0.0604 | 25.5 s | 57.0 s | 5.5 |
| router-acme | 60 s | 20 | 0 | 0 | 88.8 | $0.0676 | $0.0194 | $0.0482 | 22.4 s | 28.1 s | 4.0 |
| direct | 300 s | 20 | 0 | 0 | 88.9 | $0.0405 | $0.0153 | $0.0252 | 17.8 s | 24.7 s | 2.7 |
| router | 300 s | 20 | 0 | 0 | 89.6 | $0.0835 | $0.0176 | $0.0659 | 26.4 s | 82.4 s | 5.8 |
| direct | 300 s, asked twice | 12 | 0 | 0 | 85.2 | $0.0267 | $0.0143 | $0.0124 | 16.5 s | 24.0 s | 2.3 |
| router | 300 s, asked twice | 12 | 0 | 0 | 86.5 | $0.0545 | $0.0178 | $0.0367 | 27.1 s | 125.8 s | 6.2 |

### router vs direct, 60 s

The arms answered the same questions but differ in more than one thing (which provider answers; the tools the agent sees). The differences below belong to the whole arm, not to any one part of it. Both sides had the same web budget and deadline.

|  | router | direct | Change (95% interval) |  | Questions |
| --- | --- | --- | --- | --- | --- |
| Quality (0-100) | 84.4 | 84.4 | +0.0 (-5.4 to +5.7) | no clear difference | 10 |
| Total cost | $0.0773 | $0.0400 | +$0.0374 (+$0.0200 to +$0.0575) | worse | 10 |
| Web cost | $0.0169 | $0.0140 | +$0.0030 (-$0.0049 to +$0.0120) | no clear difference | 10 |
| Model cost | $0.0604 | $0.0260 | +$0.0344 (+$0.0244 to +$0.0454) | worse | 10 |
| Response time | 31.4 s | 20.8 s | +10.6 s (+5.0 s to +18.1 s) | worse | 10 |

20 pairs.

### router vs direct, 300 s

The arms answered the same questions but differ in more than one thing (which provider answers; the tools the agent sees). The differences below belong to the whole arm, not to any one part of it. Both sides had the same web budget and deadline.

|  | router | direct | Change (95% interval) |  | Questions |
| --- | --- | --- | --- | --- | --- |
| Quality (0-100) | 89.6 | 88.9 | +0.7 (-1.0 to +2.5) | no clear difference | 10 |
| Total cost | $0.0835 | $0.0405 | +$0.0430 (+$0.0274 to +$0.0611) | worse | 10 |
| Web cost | $0.0176 | $0.0153 | +$0.0024 (-$0.0052 to +$0.0106) | no clear difference | 10 |
| Model cost | $0.0659 | $0.0252 | +$0.0407 (+$0.0305 to +$0.0517) | worse | 10 |
| Response time | 41.6 s | 18.6 s | +23.0 s (+6.1 s to +45.6 s) | worse | 10 |

20 pairs.

### router vs direct, 300 s, asked twice

The arms answered the same questions but differ in more than one thing (which provider answers; the tools the agent sees). The differences below belong to the whole arm, not to any one part of it. Both sides had the same web budget and deadline.

|  | router | direct | Change (95% interval) |  | Questions |
| --- | --- | --- | --- | --- | --- |
| Quality (0-100) | 86.5 | 85.2 | +1.2 (-4.5 to +5.7) | no clear difference | 6 |
| Total cost | $0.0545 | $0.0267 | +$0.0278 (+$0.0095 to +$0.0471) | worse | 6 |
| Web cost | $0.0178 | $0.0143 | +$0.0035 (-$0.0082 to +$0.0150) | no clear difference | 6 |
| Model cost | $0.0367 | $0.0124 | +$0.0243 (+$0.0163 to +$0.0324) | worse | 6 |
| Response time | 44.2 s | 17.9 s | +26.3 s (+6.7 s to +57.6 s) | worse | 6 |

12 pairs.

### router vs router-acme, 60 s

Controlled: only which providers the router may use differs, so the differences below are its effect here. Both sides had the same web budget and deadline.

|  | router | router-acme | Change (95% interval) |  | Questions |
| --- | --- | --- | --- | --- | --- |
| Quality (0-100) | 84.4 | 88.8 | -4.3 (-10.2 to +1.0) | no clear difference | 10 |
| Total cost | $0.0773 | $0.0676 | +$0.0097 (-$0.0059 to +$0.0285) | no clear difference | 10 |
| Web cost | $0.0169 | $0.0194 | -$0.0024 (-$0.0094 to +$0.0062) | no clear difference | 10 |
| Model cost | $0.0604 | $0.0482 | +$0.0122 (+$0.0023 to +$0.0229) | worse | 10 |
| Response time | 31.4 s | 22.6 s | +8.8 s (+1.5 s to +17.3 s) | worse | 10 |

20 pairs.

### Without each setup

Each difference again with one setup left out. 0 of 18 verdicts change; those are marked. A verdict that changes rests on that setup, or on the number of answers it adds.

| Contrast | Left out | Quality (0-100) | Total cost | Response time |
| --- | --- | --- | --- | --- |
| router vs direct, 60 s | agent-a/model-small | +4.6 (-5.0 to +19.4) | +$0.0459 (+$0.0232 to +$0.0704) | +6.3 s (+0.4 s to +13.8 s) |
| router vs direct, 60 s | agent-b/model-large | -4.6 (-10.7 to +0.9) | +$0.0289 (+$0.0152 to +$0.0454) | +14.9 s (+7.3 s to +23.6 s) |
| router vs direct, 300 s | agent-a/model-small | +1.8 (-0.8 to +4.8) | +$0.0627 (+$0.0407 to +$0.0861) | +24.3 s (+7.5 s to +46.9 s) |
| router vs direct, 300 s | agent-b/model-large | -0.4 (-2.4 to +1.6) | +$0.0233 (+$0.0095 to +$0.0384) | +21.8 s (+4.7 s to +44.0 s) |
| router vs router-acme, 60 s | agent-a/model-small | -2.5 (-6.9 to +1.7) | +$0.0150 (-$0.0053 to +$0.0380) | +9.2 s (+1.7 s to +17.9 s) |
| router vs router-acme, 60 s | agent-b/model-large | -6.2 (-13.7 to +0.7) | +$0.0044 (-$0.0084 to +$0.0198) | +8.4 s (+0.8 s to +16.8 s) |

### Answers finished

| Contrast | Later arm finished | Reference finished | Change (95% interval) |  | Score where both finished, later / reference | Pairs scored there |
| --- | --- | --- | --- | --- | --- | --- |
| router vs direct, 60 s | 100.0% | 95.0% | +5.0% (+0.0% to +15.0%) | no clear difference | 85.5 / 88.9 | 19 of 20 |

The score where both finished is descriptive only: those pairs are selected, because an arm drops out on the questions it couldn't finish. The results above count every answer as the manifest says.

### Rerun noise and room to improve

| Contrast | Questions / cases | SD of an arm against itself, later / reference | Variance of one repeat's gap | True part of it | True gap SD | Choosing per question, over always the later arm | Over always the reference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| router vs direct, 300 s, asked twice | 6 / 6 | 2.0 / 2.0 | 44.9 | 34.9 (4.23 to 56.7) | 5.9 | +2.0 (-0.1 to +5.2), at most +2.3 | +3.3 (+0.3 to +6.1), at most +3.6 |

On the headline score, over questions asked more than once; a case is one question in one setup. The true part of the gap's variance is the covariance of the gaps from different repeats: their noise is independent, so it cancels. Below 0 means no sign that the true gap varies. The gain from choosing the better arm for each question picks on one repeat and scores on another, so it has no selection bias, but one repeat picks imperfectly. A perfect choice would gain between it and the 'at most' figure, on average: that one picks and scores on the same repeat, so noise inflates it. This limits what choosing between these two arms can add, not what a better answer than either could reach.

## 2. What a changed condition did

### Longer deadline

What changing the deadline, with the web budget held equal (60 s to 300 s) did to each arm, and to the difference between them in router vs direct. An interval that spans 0 shows no clear effect, and fewer than 5 questions get no interval.

|  | Later arm | Reference arm | Difference between them | Questions |
| --- | --- | --- | --- | --- |
| Quality (0-100) | +5.2 (-0.4 to +12.0) | +4.5 (-1.1 to +13.9) | +0.7 (-5.1 to +6.9) | 10 |
| Total cost | +$0.0062 (-$0.0040 to +$0.0178) | +$0.0006 (-$0.0036 to +$0.0056) | +$0.0056 (-$0.0061 to +$0.0186) | 10 |
| Web cost | +$0.0007 (-$0.0038 to +$0.0049) | +$0.0014 (-$0.0015 to +$0.0043) | -$0.0006 (-$0.0063 to +$0.0053) | 10 |
| Model cost | +$0.0055 (-$0.0027 to +$0.0147) | -$0.0008 (-$0.0032 to +$0.0020) | +$0.0063 (-$0.0031 to +$0.0165) | 10 |
| Response time | +10.2 s (-0.1 s to +25.1 s) | -2.2 s (-6.9 s to +1.6 s) | +12.4 s (-0.1 s to +28.6 s) | 10 |

## 3. What each arm ran

### direct, 60 s

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · acme | 38 | 1.90 | 100% | 0 | 0 | 0 | $0.0133 | 1.3 |
| extract · acme | 13 | 0.65 | 65% | 0 | 0 | 0 | $0.0006 | 0.9 |

### router, 60 s

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · borealis · fast | 44 | 2.20 | 95% | 0 | 0 | 8 | $0.0044 | 0.8 |
| read_more (page) | 17 | 0.85 | 60% | 0 | 0 | 0 | $0.0000 | 0.1 |
| search · acme | 17 | 0.85 | 60% | 0 | 0 | 0 | $0.0060 | 1.5 |
| job_status · cygnus (poll) | 12 | 0.60 | 20% | 0 | 0 | 0 | $0.0000 | 20.0 |
| extract · cygnus | 12 | 0.60 | 60% | 0 | 0 | 0 | $0.0006 | 0.8 |
| research · cygnus · high | 4 | 0.20 | 20% | 0 | 0 | 0 | $0.0060 | 2.0 |
| web_run · provider not recorded | 3 | 0.15 | 15% | 3 | 0 | 0 | $0.0000 | 0.6 |

### router-acme, 60 s

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · acme | 54 | 2.70 | 100% | 0 | 0 | 0 | $0.0189 | 1.2 |
| read_more (page) | 13 | 0.65 | 45% | 0 | 0 | 0 | $0.0000 | 0.1 |
| extract · acme | 10 | 0.50 | 50% | 0 | 0 | 0 | $0.0005 | 0.9 |
| web_run · provider not recorded | 3 | 0.15 | 15% | 3 | 0 | 0 | $0.0000 | 0.6 |

### direct, 300 s

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · acme | 42 | 2.10 | 100% | 0 | 0 | 0 | $0.0147 | 1.3 |
| extract · acme | 12 | 0.60 | 60% | 0 | 0 | 0 | $0.0006 | 0.6 |

### router, 300 s

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · borealis · fast | 39 | 1.95 | 95% | 0 | 0 | 5 | $0.0039 | 1.0 |
| read_more (page) | 20 | 1.00 | 65% | 0 | 0 | 0 | $0.0000 | 0.1 |
| search · acme | 20 | 1.00 | 55% | 0 | 0 | 0 | $0.0070 | 1.3 |
| extract · cygnus | 15 | 0.75 | 75% | 0 | 0 | 0 | $0.0008 | 0.9 |
| job_status · cygnus (poll) | 12 | 0.60 | 20% | 0 | 0 | 0 | $0.0000 | 26.3 |
| web_run · provider not recorded | 7 | 0.35 | 35% | 7 | 0 | 0 | $0.0000 | 0.6 |
| research · cygnus · high | 4 | 0.20 | 20% | 0 | 0 | 0 | $0.0060 | 2.0 |

### direct, 300 s, asked twice

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · acme | 24 | 2.00 | 100% | 0 | 0 | 0 | $0.0140 | 1.2 |
| extract · acme | 4 | 0.33 | 33% | 0 | 0 | 0 | $0.0003 | 0.8 |

### router, 300 s, asked twice

| Tool · provider · effort | Calls | Per answer | Answers using it | Errors | Refused | Provider retries | Cost per answer | Median s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| search · borealis · fast | 22 | 1.83 | 100% | 0 | 0 | 2 | $0.0037 | 1.0 |
| read_more (page) | 14 | 1.17 | 83% | 0 | 0 | 0 | $0.0000 | 0.1 |
| search · acme | 14 | 1.17 | 67% | 0 | 0 | 0 | $0.0082 | 1.3 |
| extract · cygnus | 12 | 1.00 | 100% | 0 | 0 | 0 | $0.0010 | 0.9 |
| job_status · cygnus (poll) | 6 | 0.50 | 17% | 0 | 0 | 0 | $0.0000 | 32.4 |
| web_run · provider not recorded | 4 | 0.33 | 33% | 4 | 0 | 0 | $0.0000 | 0.6 |
| research · cygnus · high | 2 | 0.17 | 17% | 0 | 0 | 0 | $0.0050 | 2.0 |

### Overhead

| Per answer | Condition | Polls | Paging calls | Failed calls | Calls after a failure | Poll s | Paging s | Failed s | Failed cost | Model turns | Model cost per turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 60 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | $0.0000 | 3.0 | $0.0085 |
| router | 60 s | 0.60 | 0.85 | 0.15 | 0.15 | 12.0 | 0.1 | 0.1 | $0.0000 | 7.5 | $0.0081 |
| router-acme | 60 s | 0.00 | 0.65 | 0.15 | 0.15 | 0.0 | 0.1 | 0.1 | $0.0000 | 6.0 | $0.0080 |
| direct | 300 s | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | $0.0000 | 3.0 | $0.0083 |
| router | 300 s | 0.60 | 1.00 | 0.35 | 0.35 | 15.8 | 0.1 | 0.2 | $0.0000 | 7.8 | $0.0084 |
| direct | 300 s, asked twice | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | $0.0000 | 2.8 | $0.0044 |
| router | 300 s, asked twice | 0.50 | 1.17 | 0.33 | 0.33 | 16.2 | 0.1 | 0.2 | $0.0000 | 8.2 | $0.0045 |

Seconds are the calls' own. Calls made at once overlap, so they can add up to more than an answer took.

### Time on the web

| Seconds per answer | Condition | Setup | Answers | Web work | On the clock | Waited to start | Most saved | Grouped by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 60 s | agent-a/model-small | 10 | 2.2 | 1.2 | 0.0 | 0.0 | issue time |
| direct | 60 s | agent-b/model-large | 10 | 3.8 | 2.0 | 0.0 | 0.0 | issue time |
| router | 60 s | agent-a/model-small | 10 | 16.4 | 16.4 | 3.2 | 1.9 | issue time |
| router | 60 s | agent-b/model-large | 10 | 15.9 | 15.9 | 2.8 | 1.5 | issue time |
| router-acme | 60 s | agent-a/model-small | 10 | 4.2 | 4.2 | – | 2.1 | start time |
| router-acme | 60 s | agent-b/model-large | 10 | 4.2 | 4.2 | – | 2.2 | start time |
| direct | 300 s | agent-a/model-small | 10 | 3.2 | 1.7 | 0.0 | 0.0 | issue time |
| direct | 300 s | agent-b/model-large | 10 | 3.1 | 1.5 | 0.0 | 0.0 | issue time |
| router | 300 s | agent-a/model-small | 10 | 20.4 | 20.4 | 3.7 | 2.2 | issue time |
| router | 300 s | agent-b/model-large | 10 | 20.6 | 20.6 | 3.1 | 2.0 | issue time |
| direct | 300 s, asked twice | agent-a/model-small | 12 | 2.9 | 1.7 | 0.0 | 0.0 | issue time |
| router | 300 s, asked twice | agent-a/model-small | 12 | 21.2 | 21.2 | 4.1 | 2.4 | issue time |

Measured: web work adds up the calls' own seconds, on the clock counts a second once however many calls ran in it, and waited to start is from the agent issuing a call to its start, added up over calls. Not measured: most saved is an upper bound for the groups found. It assumes calls issued together had all started with the first, and that none ran slower for it. Where the traces have no issue times, calls that overlap or start within 0.25 s of the last one's end are taken as issued together: a guess that can group too many calls or too few.

### New tokens

| Tokens per answer | Condition | Answers | Search text | Page text | Paging | Polling | Markup | Other | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| direct | 60 s | 20 | 4,506 | 3,397 | 0 | 0 | 1,194 | 0 | 9,098 |
| router | 60 s | 20 | 7,275 | 3,068 | 1,938 | 574 | 1,688 | 26 | 14,568 |
| router-acme | 60 s | 20 | 6,366 | 2,680 | 1,345 | 0 | 1,500 | 9 | 11,900 |
| direct | 300 s | 20 | 5,002 | 4,031 | 0 | 0 | – | 0 | 9,033 |
| router | 300 s | 20 | 6,931 | 3,995 | 2,207 | 572 | 1,876 | 38 | 15,619 |
| direct | 300 s, asked twice | 12 | 4,780 | 1,790 | 0 | 0 | 664 | 0 | 7,234 |
| router | 300 s, asked twice | 12 | 7,147 | 5,448 | 2,697 | 478 | 2,648 | 32 | 18,450 |

What web results added to the context, each counted once. Markup is the link and image markup inside those results, taken out of the other columns. Other is research and failed or refused calls. An arm with no markup figure has some uncounted: it is still in its other columns.

## 4. Where the cost and time differences come from

Exact: the parts add up to the change in recorded cost or time. A second when several kinds of call ran is shared equally among them; with no call running it is the agent's own.

### router vs direct, 60 s

Total +$0.0374 per answer = web +$0.0030 + model +$0.0344, over 20 pairs.

| Web cost per answer | router | direct | Change |
| --- | --- | --- | --- |
| search · acme | $0.0060 | $0.0133 | -$0.0073 |
| research · cygnus · high | $0.0060 | $0.0000 | +$0.0060 |
| search · borealis · fast | $0.0044 | $0.0000 | +$0.0044 |
| extract · acme | $0.0000 | $0.0006 | -$0.0006 |
| extract · cygnus | $0.0006 | $0.0000 | +$0.0006 |

- Web: 2.5 to 4.0 working web calls per answer accounts for +$0.0070; $0.00547 to $0.00424 each accounts for -$0.0040.
- Model: 3.0 to 7.5 model turns per answer accounts for +$0.0366; $0.00853 to $0.00811 each accounts for -$0.0022.

### router vs direct, 300 s

Total +$0.0430 per answer = web +$0.0024 + model +$0.0407, over 20 pairs.

| Web cost per answer | router | direct | Change |
| --- | --- | --- | --- |
| search · acme | $0.0070 | $0.0147 | -$0.0077 |
| research · cygnus · high | $0.0060 | $0.0000 | +$0.0060 |
| search · borealis · fast | $0.0039 | $0.0000 | +$0.0039 |
| extract · cygnus | $0.0008 | $0.0000 | +$0.0008 |
| extract · acme | $0.0000 | $0.0006 | -$0.0006 |

- Web: 2.7 to 4.2 working web calls per answer accounts for +$0.0076; $0.00567 to $0.00415 each accounts for -$0.0053.
- Model: 3.0 to 7.8 model turns per answer accounts for +$0.0400; $0.00828 to $0.00839 each accounts for +$0.0006.

### router vs direct, 300 s, asked twice

Total +$0.0278 per answer = web +$0.0035 + model +$0.0243, over 12 pairs.

| Web cost per answer | router | direct | Change |
| --- | --- | --- | --- |
| search · acme | $0.0082 | $0.0140 | -$0.0058 |
| research · cygnus · high | $0.0050 | $0.0000 | +$0.0050 |
| search · borealis · fast | $0.0037 | $0.0000 | +$0.0037 |
| extract · cygnus | $0.0010 | $0.0000 | +$0.0010 |
| extract · acme | $0.0000 | $0.0003 | -$0.0003 |

- Web: 2.3 to 4.5 working web calls per answer accounts for +$0.0109; $0.00614 to $0.00396 each accounts for -$0.0074.
- Model: 2.8 to 8.2 model turns per answer accounts for +$0.0236; $0.00438 to $0.00449 each accounts for +$0.0006.

### router vs router-acme, 60 s

Total +$0.0097 per answer = web -$0.0024 + model +$0.0122, over 20 pairs.

| Web cost per answer | router | router-acme | Change |
| --- | --- | --- | --- |
| search · acme | $0.0060 | $0.0189 | -$0.0129 |
| research · cygnus · high | $0.0060 | $0.0000 | +$0.0060 |
| search · borealis · fast | $0.0044 | $0.0000 | +$0.0044 |
| extract · cygnus | $0.0006 | $0.0000 | +$0.0006 |
| extract · acme | $0.0000 | $0.0005 | -$0.0005 |

- Web: 3.4 to 4.0 working web calls per answer accounts for +$0.0033; $0.00579 to $0.00424 each accounts for -$0.0057.
- Model: 6.0 to 7.5 model turns per answer accounts for +$0.0117; $0.00804 to $0.00811 each accounts for +$0.0005.

### router vs direct, 60 s: response time

Total +10.6 s per answer, over 20 pairs.

| Seconds per answer | router | direct | Change (95% interval) | agent-a/model-small | agent-b/model-large |
| --- | --- | --- | --- | --- | --- |
| polling | 12.0 | 0.0 | +12.0 s (+0.0 s to +30.0 s) | +12.0 s | +12.0 s |
| the agent itself | 15.2 | 19.2 | -4.0 s (-14.9 s to +4.5 s) | -0.3 s | -7.6 s |
| search | 3.1 | 1.2 | +1.9 s (+1.4 s to +2.5 s) | +2.3 s | +1.5 s |
| research | 0.4 | 0.0 | +0.4 s (+0.0 s to +1.0 s) | +0.4 s | +0.4 s |
| extract | 0.5 | 0.4 | +0.1 s (-0.1 s to +0.4 s) | +0.4 s | -0.2 s |
| web_run | 0.1 | 0.0 | +0.1 s (+0.0 s to +0.2 s) | +0.1 s | +0.1 s |
| paging | 0.1 | 0.0 | +0.1 s (+0.1 s to +0.1 s) | +0.1 s | +0.1 s |

### router vs direct, 300 s: response time

Total +23.0 s per answer, over 20 pairs.

| Seconds per answer | router | direct | Change (95% interval) | agent-a/model-small | agent-b/model-large |
| --- | --- | --- | --- | --- | --- |
| polling | 15.8 | 0.0 | +15.8 s (+0.0 s to +37.3 s) | +15.8 s | +15.8 s |
| the agent itself | 21.1 | 17.0 | +4.2 s (+1.8 s to +6.7 s) | +3.1 s | +5.2 s |
| search | 3.3 | 1.3 | +1.9 s (+1.4 s to +2.5 s) | +1.8 s | +2.1 s |
| extract | 0.7 | 0.3 | +0.4 s (+0.2 s to +0.7 s) | +0.5 s | +0.4 s |
| research | 0.4 | 0.0 | +0.4 s (+0.0 s to +1.0 s) | +0.4 s | +0.4 s |
| web_run | 0.2 | 0.0 | +0.2 s (+0.1 s to +0.3 s) | +0.1 s | +0.3 s |
| paging | 0.1 | 0.0 | +0.1 s (+0.1 s to +0.1 s) | +0.1 s | +0.1 s |

### router vs direct, 300 s, asked twice: response time

Total +26.3 s per answer, over 12 pairs.

| Seconds per answer | router | direct | Change (95% interval) |
| --- | --- | --- | --- |
| polling | 16.2 | 0.0 | +16.2 s (+0.0 s to +48.6 s) |
| the agent itself | 23.0 | 16.2 | +6.8 s (+1.9 s to +11.8 s) |
| search | 3.4 | 1.5 | +2.0 s (+1.1 s to +2.8 s) |
| extract | 0.9 | 0.2 | +0.7 s (+0.6 s to +0.8 s) |
| research | 0.3 | 0.0 | +0.3 s (+0.0 s to +1.0 s) |
| web_run | 0.2 | 0.0 | +0.2 s (+0.0 s to +0.4 s) |
| paging | 0.1 | 0.0 | +0.1 s (+0.1 s to +0.2 s) |

### router vs router-acme, 60 s: response time

Total +8.8 s per answer, over 20 pairs.

| Seconds per answer | router | router-acme | Change (95% interval) | agent-a/model-small | agent-b/model-large |
| --- | --- | --- | --- | --- | --- |
| polling | 12.0 | 0.0 | +12.0 s (+0.0 s to +30.0 s) | +12.0 s | +12.0 s |
| the agent itself | 15.2 | 18.4 | -3.2 s (-11.1 s to +3.8 s) | -3.9 s | -2.5 s |
| search | 3.1 | 3.6 | -0.5 s (-1.4 s to +0.4 s) | -0.2 s | -0.8 s |
| research | 0.4 | 0.0 | +0.4 s (+0.0 s to +1.0 s) | +0.4 s | +0.4 s |
| extract | 0.5 | 0.5 | +0.1 s (-0.1 s to +0.3 s) | +0.1 s | +0.0 s |
| paging | 0.1 | 0.1 | +0.0 s (+0.0 s to +0.1 s) | +0.0 s | +0.0 s |
| web_run | 0.1 | 0.1 | +0.0 s (-0.1 s to +0.1 s) | -0.1 s | +0.1 s |

## 5. What goes with better or worse answers

Observed, not caused. An arm picks its tools after seeing the question, so a group can score as it does because its questions are harder: compare the reference arm's score. To show a cause, run the same questions with only that choice changed.

### router vs direct, 60 s

| What router ran | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| extract + research + search | 2 | 58.1 | +6.0 | +0.9 | +$0.0914 | +26.5 s |
| research + search | 1 | 87.2 | -16.3 | -0.8 | +$0.1025 | +35.8 s |
| extract + search | 5 | 88.3 | -1.2 (-2.8 to +0.3) | -0.5 | +$0.0233 | +6.3 s |
| search | 4 | 90.3 | +1.3 | +0.4 | +$0.0230 | +5.7 s |

| Question type | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| extract | 3 | 88.8 | -2.0 | -0.6 | +$0.0264 | +5.7 s |
| search | 5 | 89.4 | +1.0 (-0.6 to +3.2) | +0.5 | +$0.0213 | +6.3 s |
| research | 2 | 65.4 | +0.5 | +0.1 | +$0.0941 | +28.8 s |

| Setup | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| agent-b/model-large | 10 | 81.8 | +4.6 (-5.0 to +19.4) | +2.3 | +$0.0459 | +6.3 s |
| agent-a/model-small | 10 | 87.0 | -4.6 (-10.7 to +0.9) | -2.3 | +$0.0289 | +14.9 s |

| router used | Change where used | Change where not | Reference score, used / not | Questions, used / not |
| --- | --- | --- | --- | --- |
| extract · cygnus | +0.6 (-6.7 to +8.4) | -0.9 (-7.2 to +3.1) | 80.7 / 90.0 | 7 / 5 |
| search · acme | -4.5 (-11.0 to +0.0) | +6.8 (-5.3 to +26.6) | 89.4 / 77.0 | 9 / 7 |

### router vs direct, 300 s

| What router ran | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| research + search | 2 | 85.7 | +5.4 | +0.8 | +$0.1025 | +80.4 s |
| search | 2 | 90.2 | -2.0 | -0.2 | +$0.0415 | +8.4 s |
| extract + research + search | 1 | 86.9 | +3.2 | +0.2 | +$0.0607 | +104.2 s |
| extract + search | 8 | 89.6 | -0.1 (-1.9 to +1.3) | -0.1 | +$0.0292 | +7.1 s |

| Question type | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| research | 2 | 86.0 | +4.9 | +1.0 | +$0.0920 | +86.3 s |
| extract | 3 | 89.4 | -0.5 | -0.1 | +$0.0229 | +4.4 s |
| search | 5 | 89.8 | -0.3 (-2.8 to +2.3) | -0.1 | +$0.0355 | +8.9 s |

| Setup | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| agent-b/model-large | 10 | 88.2 | +1.8 (-0.8 to +4.8) | +0.9 | +$0.0627 | +24.3 s |
| agent-a/model-small | 10 | 89.7 | -0.4 (-2.4 to +1.6) | -0.2 | +$0.0233 | +21.8 s |

| router used | Change where used | Change where not | Reference score, used / not | Questions, used / not |
| --- | --- | --- | --- | --- |
| search · acme | +0.4 (-2.1 to +2.9) | +1.1 (-0.7 to +3.7) | 89.6 / 88.2 | 9 / 8 |

### router vs direct, 300 s, asked twice

| What router ran | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| extract + research + search | 1 | 84.4 | +8.0 | +1.3 | +$0.0607 | +104.0 s |
| extract + search | 5 | 85.4 | -0.1 (-5.2 to +5.0) | -0.1 | +$0.0212 | +10.7 s |

| Question type | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| research | 1 | 84.4 | +8.0 | +1.3 | +$0.0607 | +104.0 s |
| search | 3 | 86.1 | -1.7 | -0.9 | +$0.0313 | +14.5 s |
| extract | 2 | 84.4 | +2.3 | +0.8 | +$0.0060 | +5.0 s |

### router vs router-acme, 60 s

| What router ran | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| extract + research + search | 2 | 87.0 | -22.8 | -3.4 | +$0.0445 | +32.5 s |
| research + search | 1 | 86.3 | -15.4 | -0.8 | +$0.1008 | +40.4 s |
| search | 4 | 92.0 | -0.4 | -0.1 | +$0.0017 | +4.4 s |
| extract + search | 5 | 87.1 | +0.0 (-4.8 to +3.3) | +0.0 | -$0.0057 | +0.8 s |

| Question type | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| research | 2 | 86.8 | -21.0 | -4.2 | +$0.0585 | +34.4 s |
| extract | 3 | 87.4 | -0.6 | -0.2 | -$0.0095 | -2.1 s |
| search | 5 | 90.4 | +0.1 (-2.2 to +2.6) | +0.0 | +$0.0017 | +5.1 s |

| Setup | Questions | Reference score | Change in the group | Share of the whole gap | Cost | Time |
| --- | --- | --- | --- | --- | --- | --- |
| agent-a/model-small | 10 | 88.7 | -6.2 (-13.7 to +0.7) | -3.1 | +$0.0044 | +8.4 s |
| agent-b/model-large | 10 | 88.9 | -2.5 (-6.9 to +1.7) | -1.2 | +$0.0150 | +9.2 s |

| router used | Change where used | Change where not | Reference score, used / not | Questions, used / not |
| --- | --- | --- | --- | --- |
| extract · cygnus | -5.7 (-13.8 to +1.2) | -2.3 (-7.7 to +2.0) | 87.1 / 91.3 | 7 / 5 |
| search · acme | -4.5 (-12.5 to +1.9) | -4.0 (-8.8 to -0.1) | 89.4 / 87.8 | 9 / 7 |

## 6. Bottlenecks to test next

Only measures whose verdict is worse appear here. These are not summed: lifts can overlap. The next test changes one likely driver while keeping the same questions.

| Contrast | What got worse | Metric | Change | Questions | Certainty | Next test |
| --- | --- | --- | --- | --- | --- | --- |
| router vs direct, 300 s | response time | Response time | +23.0 s (+6.1 s to +45.6 s) | 10 | measured difference | Use the time split to pick the largest delay, then replay that change. |
| router vs direct, 300 s, asked twice | response time | Response time | +26.3 s (+6.7 s to +57.6 s) | 6 | measured difference | Use the time split to pick the largest delay, then replay that change. |
| router vs direct, 60 s | response time | Response time | +10.6 s (+5.0 s to +18.1 s) | 10 | measured difference | Use the time split to pick the largest delay, then replay that change. |
| router vs router-acme, 60 s | response time | Response time | +8.8 s (+1.5 s to +17.3 s) | 10 | measured difference | Use the time split to pick the largest delay, then replay that change. |
| router vs direct, 300 s | model cost | Model cost | +$0.0407 (+$0.0305 to +$0.0517) | 10 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs direct, 300 s | total cost | Total cost | +$0.0430 (+$0.0274 to +$0.0611) | 10 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs direct, 300 s, asked twice | model cost | Model cost | +$0.0243 (+$0.0163 to +$0.0324) | 6 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs direct, 300 s, asked twice | total cost | Total cost | +$0.0278 (+$0.0095 to +$0.0471) | 6 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs direct, 60 s | model cost | Model cost | +$0.0344 (+$0.0244 to +$0.0454) | 10 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs direct, 60 s | total cost | Total cost | +$0.0374 (+$0.0200 to +$0.0575) | 10 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |
| router vs router-acme, 60 s | model cost | Model cost | +$0.0122 (+$0.0023 to +$0.0229) | 10 | measured difference | Use the cost split to pick the largest cost driver, then replay that change. |

-1 more measured losses are in the JSON report.

## 7. Matched examples

The same question and setup in both arms: score, total cost, time and calls. They illustrate; they were picked for the size of the change.

### router vs direct, 60 s

Largest gains:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q10 | agent-b/model-large | +64.8 | 64.8, $0.1660, 57.0 s: 3× search · borealis · fast, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | timeout (stopped at the deadline), 0.0, $0.0429, 60.0 s: 1× search · acme, 1× extract · acme |
| q07 | agent-a/model-small | +5.7 | 90.0, $0.0434, 29.2 s: 4× search · borealis · fast, 2× read_more (page) | 84.3, $0.0157, 14.9 s: 1× search · acme |
| q07 | agent-b/model-large | +4.6 | 99.5, $0.0952, 25.3 s: 1× search · acme, 3× search · borealis · fast, 1× read_more (page) | 94.9, $0.0443, 15.0 s: 1× search · acme, 1× extract · acme |
| q09 | agent-b/model-large | +3.4 | 97.5, $0.1005, 27.0 s: 2× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 1× read_more (page) | 94.1, $0.0661, 22.3 s: 3× search · acme, 1× extract · acme |
| q08 | agent-a/model-small | +2.7 | 87.2, $0.0374, 23.8 s: 4× search · borealis · fast, 1× extract · cygnus | 84.5, $0.0273, 17.0 s: 2× search · acme |

Largest losses:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q10 | agent-a/model-small | -25.4 | 62.2, $0.0968, 57.0 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 87.6, $0.0353, 17.4 s: 3× search · acme |
| q05 | agent-a/model-small | -21.3 | 65.5, $0.1045, 57.0 s: 3× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 1× research · cygnus · high, 3× job_status · cygnus (poll) | 86.8, $0.0150, 14.2 s: 1× search · acme |
| q05 | agent-b/model-large | -16.3 | 70.9, $0.1597, 57.0 s: 2× search · borealis · fast, 2× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 87.2, $0.0572, 21.2 s: 3× search · acme |
| q09 | agent-a/model-small | -6.0 | 91.1, $0.0407, 20.4 s: 2× search · borealis · fast, 1× search · acme, 1× extract · cygnus | 97.1, $0.0204, 16.9 s: 1× search · acme, 1× extract · acme |
| q06 | agent-b/model-large | -5.7 | 84.1, $0.1089, 27.4 s: 1× web_run · provider not recorded, 3× search · acme, 1× extract · cygnus | 89.8, $0.0444, 15.6 s: 1× search · acme, 1× extract · acme |

### router vs direct, 300 s

Largest gains:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q05 | agent-b/model-large | +9.6 | 89.3, $0.1680, 130.1 s: 3× search · borealis · fast, 2× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 79.7, $0.0479, 14.1 s: 2× search · acme |
| q02 | agent-b/model-large | +8.6 | 96.6, $0.1325, 32.8 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 2× read_more (page) | 88.0, $0.0577, 20.8 s: 3× search · acme |
| q01 | agent-b/model-large | +7.0 | 93.5, $0.1014, 24.0 s: 1× web_run · provider not recorded, 1× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 1× read_more (page) | 86.5, $0.0550, 17.4 s: 3× search · acme |
| q10 | agent-a/model-small | +4.1 | 92.7, $0.0791, 82.4 s: 3× search · borealis · fast, 1× research · cygnus · high, 3× job_status · cygnus (poll) | 88.6, $0.0282, 19.6 s: 2× search · acme, 1× extract · acme |
| q06 | agent-a/model-small | +3.6 | 92.0, $0.0317, 21.9 s: 2× search · borealis · fast, 1× extract · cygnus, 1× read_more (page) | 88.4, $0.0213, 15.9 s: 1× search · acme, 1× extract · acme |

Largest losses:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q04 | agent-a/model-small | -5.7 | 85.2, $0.0515, 24.4 s: 2× search · borealis · fast, 2× search · acme, 1× extract · cygnus | 90.9, $0.0161, 15.0 s: 1× search · acme |
| q06 | agent-b/model-large | -4.6 | 84.3, $0.0972, 27.6 s: 1× web_run · provider not recorded, 2× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 88.9, $0.0466, 16.0 s: 1× search · acme, 1× extract · acme |
| q08 | agent-a/model-small | -4.3 | 87.1, $0.0506, 26.7 s: 2× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 91.4, $0.0339, 19.9 s: 3× search · acme |
| q08 | agent-b/model-large | -3.2 | 88.1, $0.1259, 26.2 s: 1× web_run · provider not recorded, 1× search · borealis · fast, 3× search · acme, 1× read_more (page) | 91.3, $0.0452, 14.2 s: 1× search · acme, 1× extract · acme |
| q01 | agent-a/model-small | -2.2 | 88.5, $0.0380, 27.5 s: 2× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 90.7, $0.0339, 19.6 s: 3× search · acme |

### router vs direct, 300 s, asked twice

Largest gains:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q01 | agent-a/model-small | +10.4 | 96.1, $0.0380, 28.3 s: 2× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 85.7, $0.0339, 18.1 s: 3× search · acme |
| q05 | agent-a/model-small | +9.3 | 91.5, $0.0940, 125.8 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 82.2, $0.0333, 24.0 s: 3× search · acme |
| q06 | agent-a/model-small | +7.7 | 90.2, $0.0317, 23.0 s: 2× search · borealis · fast, 1× extract · cygnus, 1× read_more (page) | 82.5, $0.0213, 14.4 s: 1× search · acme, 1× extract · acme |
| q05 | agent-a/model-small | +6.6 | 93.2, $0.0940, 128.3 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 86.6, $0.0333, 22.1 s: 3× search · acme |
| q01 | agent-a/model-small | +4.5 | 92.1, $0.0380, 28.1 s: 2× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 87.6, $0.0339, 19.1 s: 3× search · acme |

Largest losses:

| Question | Setup | Change | router | direct |
| --- | --- | --- | --- | --- |
| q04 | agent-a/model-small | -12.0 | 75.2, $0.0515, 26.2 s: 2× search · borealis · fast, 2× search · acme, 1× extract · cygnus | 87.2, $0.0161, 13.8 s: 1× search · acme |
| q04 | agent-a/model-small | -6.8 | 79.5, $0.0515, 23.3 s: 2× search · borealis · fast, 2× search · acme, 1× extract · cygnus | 86.3, $0.0161, 13.4 s: 1× search · acme |
| q02 | agent-a/model-small | -5.5 | 80.8, $0.0699, 35.6 s: 1× web_run · provider not recorded, 3× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 86.3, $0.0154, 14.6 s: 1× search · acme |
| q03 | agent-a/model-small | -2.6 | 84.5, $0.0420, 24.3 s: 1× web_run · provider not recorded, 1× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page) | 87.1, $0.0404, 23.3 s: 3× search · acme, 1× extract · acme |
| q02 | agent-a/model-small | -0.8 | 82.6, $0.0699, 37.4 s: 1× web_run · provider not recorded, 3× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 2× read_more (page) | 83.4, $0.0154, 12.6 s: 1× search · acme |

### router vs router-acme, 60 s

Largest gains:

| Question | Setup | Change | router | router-acme |
| --- | --- | --- | --- | --- |
| q03 | agent-a/model-small | +8.4 | 84.5, $0.0347, 25.7 s: 1× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page) | 76.1, $0.0423, 22.2 s: 2× search · acme, 1× extract · acme, 1× read_more (page) |
| q07 | agent-b/model-large | +6.6 | 99.5, $0.0952, 25.3 s: 1× search · acme, 3× search · borealis · fast, 1× read_more (page) | 92.9, $0.0615, 15.3 s: 2× search · acme |
| q09 | agent-b/model-large | +4.3 | 97.5, $0.1005, 27.0 s: 2× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 1× read_more (page) | 93.2, $0.1206, 30.8 s: 1× web_run · provider not recorded, 4× search · acme, 1× extract · acme |
| q08 | agent-b/model-large | +3.5 | 86.1, $0.0988, 28.6 s: 1× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 2× read_more (page) | 82.6, $0.0788, 17.8 s: 3× search · acme |
| q07 | agent-a/model-small | +2.6 | 90.0, $0.0434, 29.2 s: 4× search · borealis · fast, 2× read_more (page) | 87.4, $0.0498, 22.0 s: 3× search · acme, 1× extract · acme |

Largest losses:

| Question | Setup | Change | router | router-acme |
| --- | --- | --- | --- | --- |
| q10 | agent-a/model-small | -28.5 | 62.2, $0.0968, 57.0 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 90.7, $0.0495, 22.8 s: 1× web_run · provider not recorded, 3× search · acme |
| q05 | agent-a/model-small | -27.2 | 65.5, $0.1045, 57.0 s: 3× search · acme, 1× search · borealis · fast, 1× extract · cygnus, 1× research · cygnus · high, 3× job_status · cygnus (poll) | 92.7, $0.0506, 22.7 s: 3× search · acme, 1× extract · acme |
| q05 | agent-b/model-large | -15.4 | 70.9, $0.1597, 57.0 s: 2× search · borealis · fast, 2× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 86.3, $0.0589, 16.6 s: 2× search · acme |
| q10 | agent-b/model-large | -12.8 | 64.8, $0.1660, 57.0 s: 3× search · borealis · fast, 1× extract · cygnus, 1× read_more (page), 1× research · cygnus · high, 3× job_status · cygnus (poll) | 77.6, $0.1338, 28.1 s: 4× search · acme, 1× extract · acme, 1× read_more (page) |
| q06 | agent-a/model-small | -10.1 | 81.0, $0.0461, 25.4 s: 3× search · borealis · fast, 1× search · acme, 1× extract · cygnus | 91.1, $0.0450, 26.9 s: 2× search · acme, 1× extract · acme, 2× read_more (page) |

## 8. Record

**How it counts**

- Quality (0-100): a failed answer counts 0; an unscored one is left out.
- Intervals: 95% bootstrap over questions, 2000 resamples, seed 11; every answer to one question is drawn together.
- Each verdict reads its own interval; none is adjusted for how many measures there are.
- Percentiles: nearest_rank. Fewer than 5 questions get no interval and no verdict.
- Quality is an invented judge score.

**Arms**

- direct: agent with one provider's own tools
- router: agent with a router over three providers
- router-acme: the same router, allowed only the provider acme

**Versions**

- router: 0.0.0-example
- judge: example-judge-1

**Prices**

- web calls: invented list prices (as of 2026-01-01)
- models: invented price per turn

**Left out**

- 1 questions: its page was gone before the first arm ran

**Not compared**

- router vs router-acme, condition 300 s: no question was answered by both arms in one setup
- router vs router-acme, condition 300 s, asked twice: no question was answered by both arms in one setup

**Missing from the traces**

- direct, 60 s: 51 of 51 working calls with no effort level
- router, 60 s: 29 of 77 working calls with no effort level
- router-acme, 60 s: 64 of 64 working calls with no effort level
- router-acme, 60 s: 80 of 80 calls with no issue time
- direct, 300 s: 54 of 54 working calls with no effort level
- direct, 300 s: 12 of 12 pages with no markup count
- router, 300 s: 35 of 78 working calls with no effort level
- direct, 300 s, asked twice: 28 of 28 working calls with no effort level
- router, 300 s, asked twice: 26 of 50 working calls with no effort level

**Known limits**

- Every number here is made up to show the report's form.

**Arithmetic check**

- 20 of 20 splits add up to what they split.
