# English telecom NER annotation guidelines

Annotate the customer's original words. Use half-open Python character offsets, including meaningful internal spaces and punctuation. Omit surrounding quotes, sentence punctuation, articles and possessive determiners unless they belong to the expression. Preserve case, spelling and repeated words. Annotate each actual mention separately. Never infer a provider, place, cause, device or intent from a customer's name or account details.

## Boundaries and precedence

- Use flat entities. Prefer the longest meaningful name within a category. Include the model number or plan modifier. In "5GB data plan" split the value with its unit (QUANTITY) from "data plan" (PLAN). Recognize a monetary amount only with a currency and a technical quantity only with a supported unit.
- Preserve a literal ERROR_MESSAGE as one span. Outside literal messages, separate independent mentions. A product name or complete service phrase takes precedence over an embedded generic technology or device. "Wi-Fi calling" is SERVICE. "SIM card" and "eSIM" are DEVICE, "SIM slot" and "SIM tray" are DEVICE_COMPONENT, "SIM activation" is SERVICE.
- ISSUE covers every explicitly experienced malfunction, inability, loss, damage or unwanted charge. Keep the shortest contiguous wording that still expresses the symptom, including negation, recurrence or an adverse qualifier. "Not working properly" qualifies when the object is identifiable. In "some trouble with my streaming service. I'm unable to watch videos", mark SERVICE "streaming service" and ISSUE "unable to watch videos". Neutral topics such as "coverage", "data usage" and "battery life", generic complaints, requests, emotions, denied failures and hypothetical risks do not qualify. "Brightness is too low" is a symptom, while "brightness" alone is a setting.
- TROUBLESHOOTING_ACTION requires a concrete corrective step the customer has already attempted. Making a payment, activating a service, forwarding calls or backing up data qualifies only when the customer explicitly did it to resolve an existing problem. Omit introductions such as "I tried", retain necessary complements, and tag coordinated steps separately. Ordinary use, initial setup, requested, suggested, future, denied or hypothetical steps do not qualify. "Tried everything", "troubleshoot", "fix" and "resolve" alone name no concrete step. In "I cleared the cache and reset the settings", keep both complete actions. In "I haven't tried restarting my phone", only "phone" is eligible.
- Separate a device or other object from an action or symptom only if the residual phrase remains meaningful. "Restarting" and "phone" can stand separately. Keep "unable to watch videos" and "not letting me authenticate my identity" whole. Omit a nested entity when separation would remove an essential complement. Preserve source text and offsets throughout.
- Cables and adapters are DEVICE. Physical slots, trays and screens are DEVICE_COMPONENT. Volume, brightness, settings and credentials are not physical parts. Keep "Wi-Fi router" as DEVICE, "Wi-Fi calling" as SERVICE, and standalone "Wi-Fi" or "5G" as TECHNOLOGY. Distinguish a service or feature from a PLAN (package or subscription), APPLICATION (software) and TECHNOLOGY (standard or protocol).
- ERROR_MESSAGE contains only the literal error content or code. Omit quotes and reporting phrases such as "it says", "I'm getting an error" and "error message saying that". If the latter introduces "the devices are not compatible" or "my account is not set up for international calls", keep the complete clause after "that".
- LOCATION and PROVIDER require names. "Abroad", "my area", "carrier" and "provider" alone are ineligible. PAYMENT_METHOD requires an instrument or payment technology. A bill, balance or charge alone is ineligible. TIME requires a date, time, duration or deadline.
- Only the regex annotator emits MONEY and QUANTITY. The LLM returns the other 13 labels and leaves those numeric values outside every span. In "5GB data plan" return PLAN "data plan". The merger adds QUANTITY "5GB" with regex provenance. This yields the full 15-class annotation.
- For a repeated substring count its exact case-sensitive occurrences from the left starting at 1. If "phone" first occurs within a longer token, that occurrence still counts in locating the quoted substring. Select the occurrence belonging to the intended mention.
- Return only a JSON object with entities and a boolean needs_review. Each entity has exactly text, label and occurrence. Return each eligible occurrence once, with its exact case-sensitive spelling and no offsets. Flag genuine ambiguity. Routine changes to dictionary candidates do not require a flag. Greetings, names, account identifiers and emotion alone yield no entities. An empty LLM list can still receive regex values at merge time. For a validation error, return a complete corrected annotation. A failed request never becomes an empty annotation.

## Decisions by class

| Class | Positive phrase | Exclude or assign elsewhere |
| --- | --- | --- |
| DEVICE | Samsung Galaxy S21 | SIM tray |
| DEVICE_COMPONENT | screen | charger |
| SERVICE | international voicemail | Wi-Fi standard |
| PLAN | Mobile Hotspot Plan | plan to travel |
| APPLICATION | messaging app | call forwarding |
| TECHNOLOGY | 4G LTE | Union VPN subscription |
| ISSUE | calls keep dropping | some issues, keep running into issues, not some issues, this problem |
| ERROR_MESSAGE | Error 404 | an error message, there's an error |
| TIME | last week | a few times |
| LOCATION | Japan | my area, international, restaurant |
| MONEY | $30 | account number 123456 |
| QUANTITY | 5GB | 5G network |
| PROVIDER | Mint Mobile | my provider |
| PAYMENT_METHOD | contactless payments | my bill |
| TROUBLESHOOTING_ACTION | restarting | should I restart |

The exclusions above apply to standalone spans. A longer named location or literal message may contain the same words.

## Excerpts from the fixed training split

| Original excerpt | Decision |
| --- | --- |
| I'm using a Samsung Galaxy S21. | Include the whole model as DEVICE. |
| The phone's screen is cracked | DEVICE "phone", DEVICE_COMPONENT "screen", ISSUE "is cracked". |
| voicemail, call forwarding, and call waiting | Three independent SERVICE spans. |
| my Mobile Hotspot Plan | Include the modifier and omit "my". |
| my messaging app | APPLICATION is "messaging app". |
| 4G LTE connectivity | TECHNOLOGY is "4G LTE". |
| calls keep dropping | Annotate the observed symptom. |
| it keeps saying "server not found" | Exclude the quotes from ERROR_MESSAGE. |
| to Japan next week | LOCATION "Japan", TIME "next week". |
| from Mint Mobile, they're offering me a free phone and a lower monthly rate of $30 | PROVIDER "Mint Mobile", DEVICE "phone", MONEY "$30". |
| the 20GB data plan | QUANTITY "20GB", PLAN "data plan". |
| my contactless payments | PAYMENT_METHOD includes the plural ending. |
| I've tried restarting my phone and clearing my cache | Tag each attempted action and the device separately. |
| my account number is 1234567890 | This excerpt contains no eligible mention. |
