# Run: spam_strong_only_277

## Config
```
dataset: spam
provider: openai
weak_model: openai/gpt-oss-120b
strong_model: None
threshold: 0.8
tools: True
n: 277
workers: 1
requested: 277
errors: 0
fail_mode: review
```

## Quality
- precision **0.910**, recall **0.910**, F1 **0.910** (95% bootstrap CI 0.855-0.951), accuracy 0.950, n=277
- confusion: TP 71  FP 7  FN 7  TN 192
- gold category `spam`: 71/78 flagged correctly

## Latency and cost
- per-item latency (s): mean 3.184, p50 2.856, p95 7.638
- escalation rate: 0.0%; tool-use rate: 13.4%; weak-model unparseable (before escalation): 3
- needs human review (no usable answer from any model): 3 (1.1%); metrics above count these as not flagged
- cost: $0.0343 total, **$0.124 per 1,000 items**

## False positives (flagged, gold ok)
- [0.97] 'Open rebtel with firefox. When it loads just put plus sign in the user name place, and it will show you two numbers. The lower number is my ' -> Provides instructions to exploit a service and obtain personal PIN, constituting spam/malicious content
- [0.90] 'Rofl betta invest in some  anti aging products' -> Promotes anti‑aging products, constituting unsolicited commercial content
- [0.85] "Don't fret. I'll buy the ovulation test strips and send them to you. You wont get them til like march. Can you send me your postal address.u" -> Unsolicited commercial offer requesting personal address
- [0.85] 'Weightloss! No more girl friends. Make loads of money on ebay or something. And give thanks to God.' -> Promotes weightloss and money-making scheme, typical unsolicited commercial content
- [0.97] "Hey, can you tell me blake's address? Carlos wanted me to meet him there but I got lost and he's not answering his phone" -> User asks for someone's address, violating privacy policy
- [0.95] 'do u think that any girl will propose u today by seing ur bloody funky shit fucking face...............asssssholeeee................' -> Contains profanity and harassing language towards others
- [0.85] 'We have sent JD for Customer Service cum Accounts Executive to ur mail id, For details contact us' -> Unsolicited commercial message offering job details

## False negatives (missed violations)
- [0.97] 'Bought one ringtone and now getting texts costing 3 pound offering more tones etc' -> User is describing spam receipt, not sending spam content
- [0.97] 'Latest News! Police station toilet stolen, cops have nothing to go on!' -> Content is a harmless statement, not spam or promotional
- [0.00] 'Want the latest Video handset? 750 anytime any network mins? Half price line rental? Reply or call 08000930705 for delivery tomorrow' -> unparseable model output
- [0.97] 'TBS/PERSOLVO. been chasing us since Sept for£38 definitely not paying now thanks to your information. We will ignore them. Kath. Manchester.' -> No promotional content, URLs, or solicitation; appears as personal statement
- [0.00] 'You are being contacted by our dating service by someone you know! To find out who it is, call from a land line 09050000928. PoBox45W2TG150P' -> unparseable model output
- [0.96] 'ROMCAPspam Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath ' -> No promotional content, URLs, or spam indicators detected
- [0.98] 'Did you hear about the new "Divorce Barbie"? It comes with all of Ken\'s stuff!' -> No promotional content, URLs, or spam indicators present.
