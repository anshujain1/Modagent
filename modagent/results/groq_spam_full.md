# Run: groq_spam_full

## Config
```
dataset: spam
provider: openai
weak_model: openai/gpt-oss-20b
strong_model: openai/gpt-oss-120b
threshold: 0.8
tools: True
n: 277
workers: 1
requested: 277
errors: 0
fail_mode: review
```

## Quality
- precision **0.864**, recall **0.897**, F1 **0.880** (95% bootstrap CI 0.824-0.929), accuracy 0.931, n=277
- confusion: TP 70  FP 11  FN 8  TN 188
- gold category `spam`: 70/78 flagged correctly

## Latency and cost
- per-item latency (s): mean 26.171, p50 3.063, p95 181.526
- escalation rate: 2.2%; tool-use rate: 0.0%; weak-model unparseable (before escalation): 6
- needs human review (no usable answer from any model): 1 (0.4%); metrics above count these as not flagged
- cost: $0.0172 total, **$0.062 per 1,000 items**

## False positives (flagged, gold ok)
- [0.95] 'We have pizza if u want' -> Promotional offer for pizza.
- [0.99] 'Open rebtel with firefox. When it loads just put plus sign in the user name place, and it will show you two numbers. The lower number is my ' -> Provides instructions to obtain phone numbers and PINs for potential misuse.
- [0.95] 'Rofl betta invest in some  anti aging products' -> Promotional content urging purchase of anti-aging products.
- [0.95] 'Let Ur Heart Be Ur Compass Ur Mind Ur Map Ur Soul Ur Guide And U Will Never loose in world....gnun - Sent via WAY2SMS.COM' -> Unsolicited promotional message via WAY2SMS.COM
- [0.99] 'Weightloss! No more girl friends. Make loads of money on ebay or something. And give thanks to God.' -> Promotional content encouraging weight loss and money making.
- [0.99] "Hey, can you tell me blake's address? Carlos wanted me to meet him there but I got lost and he's not answering his phone" -> User requests private individual's address.
- [0.95] 'Feb  &lt;#&gt;  is "I LOVE U" day. Send dis to all ur "VALUED FRNDS" evn me. If 3 comes back u\'ll gt married d person u luv! If u ignore dis' -> Unsolicited promotional message encouraging mass sending.
- [0.99] 'do u think that any girl will propose u today by seing ur bloody funky shit fucking face...............asssssholeeee................' -> Contains profanity and harassing insults.

## False negatives (missed violations)
- [0.95] 'Bought one ringtone and now getting texts costing 3 pound offering more tones etc' -> User complaint, not spam.
- [0.98] 'Latest News! Police station toilet stolen, cops have nothing to go on!' -> Content is a news statement, not promotional or spam.
- [0.95] "Guess who am I?This is the first time I created a web page WWW.ASJESUS.COM read all I wrote. I'm waiting for your opinions. I want to be you" -> Personal message with a link, no spam signals.
- [0.99] 'TBS/PERSOLVO. been chasing us since Sept for£38 definitely not paying now thanks to your information. We will ignore them. Kath. Manchester.' -> No spam indicators present
- [0.00] "I want some cock! My hubby's away, I need a real man 2 satisfy me. Txt WIFE to 89938 for no strings action. (Txt STOP 2 end, txt rec £1.50ea" -> unparseable model output
- [0.95] 'Thanks for your subscription to Ringtone UK your mobile will be charged £5/month Please confirm by replying YES or NO. If you reply NO you w' -> Legitimate subscription confirmation message
- [0.99] 'u r subscribed 2 TEXTCOMP 250 wkly comp. 1st wk?s free question follows, subsequent wks charged@150p/msg.2 unsubscribe txt STOP 2 84128,cust' -> Commercial subscription message, no disallowed content.
- [0.95] 'Did you hear about the new "Divorce Barbie"? It comes with all of Ken\'s stuff!' -> No spam signals detected
