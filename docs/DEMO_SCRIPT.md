# Demo video script (about 6 to 7 minutes, one speaker: Pranavi)

**Before recording**
* Open the deployed app (or `streamlit run app.py`), click **Reset demo data** in the sidebar and start on the **💬 Assistant** tab. Zoom the browser to about 110% so the cards are readable.
* The free Gemini tier allows about 15 requests a minute and one prompt uses several, so pause the recording while the agent works if it is slow, and leave about a minute between prompts. Cut the waits in editing.
* Lines in quotes are spoken. Everything else is what to do on screen.

## 0:00 Intro (40 s)
On screen: the dashboard header and the stat cards.

"Hi, I'm Pranavi, and this is **LifeOps Agent**, our CDS405 project, built by Isha, Nayana and me. Everyone juggles bills, appointments, renewals and follow-ups across different apps, and those apps only remind you. You still have to decide what to do, compare options, avoid clashes and pay. LifeOps is an agent that actually acts: it understands what you're responsible for, books, schedules, pays and follows up, negotiates conflicts in time, priority and cost, and learns how you like things done."

## 0:40 Architecture (60 s)
Open the **🏗️ Architecture** tab and point along the graph from top to bottom.

"It's built with LangGraph as three agents. The **Intent Agent** uses Gemini structured output to turn a messy message into typed tasks with dates, priorities and costs. The **Executor Agent** runs a ReAct loop: Gemini decides which of our 16 tools to call, looks at the result and repeats until the job is done. The tools include two live APIs, weather from Open-Meteo and public holidays from Nager.Date, and RAG over my personal documents, like my insurance policy and lease, stored in ChromaDB. Finally, the **Reflection Agent** checks the outcome and saves any new preferences. Bookings and payments are simulated, so the demo is safe, and anything risky waits for my approval."

## 1:40 Scenario 1: understand and act (90 s)
Open **📅 Calendar & Tasks** and point at the seeded week.

"Here's my week: an exam, a team meeting, a gym session and a movie."

Go back to **💬 Assistant** and click **💡 New responsibilities** in the sidebar. The prompt is:
*My electricity bill of ₹1,350 is due this Friday, my car insurance renews on 20 December (₹12,400), and I need a dentist check-up sometime in the next 5 days.*

While the live steps stream in:
"You can watch it work. It understood three tasks, checked my calendar, and searched my documents for late fees and grace periods."

When the reply appears, point at each part:
"The electricity bill is under my ₹2,000 auto-pay limit, so it **paid it** and gave me a reference number. The insurance is above the limit, so it is **waiting for my approval**: that's the human in the loop. And it booked the dentist at a time that doesn't clash with my exam, and set a reminder."

Open **🧠 Reasoning log** and expand the RAG entry, then the negotiation entry.
"Every decision is logged. Here it found that my insurance has no grace period, and here is the ranking of dentist slots, with the score breakdown for time, cost, rating, distance and live weather."

## 3:10 Scenario 2: learning preferences (60 s)
Back on **💬 Assistant**, click **🧠 Teach a preference**:
*I prefer morning appointments and keep bookings under ₹1,000.*

Open **⚙️ Preferences**.
"It saved both preferences, with the reason for each. Now let's see if it uses them."

On **💬 Assistant**, type: *Book me a plumber this week.*
"It picked a morning slot under ₹1,000."
Open the newest negotiation entry in **🧠 Reasoning log**: "And the score breakdown shows why: morning slots get the time bonus, and anything over budget loses points."

## 4:10 Scenario 3: conflict negotiation (60 s)
Click **⚔️ Force a conflict**:
*Book a dentist on the day of my exam, it's important, and pay my rent of ₹18,000.*

"My exam is high priority, so the agent will never move it. It books the dentist around the exam instead. If a lower-priority event like the movie or the gym were in the way, it would move that one and tell me why. It only moves an event when there's a real clash. The ₹18,000 rent is over my limit, so it goes to Approvals."

Open **🙋 Approvals**. Click **Approve** on the rent and **Reject** on the insurance.
"I'll approve the rent, and reject the insurance, say I'm renewing it through my bank myself. The rejected request moves down here, and if I change my mind I can re-submit it."

Open **⚙️ Preferences** and scroll to **Feedback history**.
"Both decisions are recorded here. The agent learns from what I do, not just what I say: if I keep approving payments above my limit, it raises the limit."

## 5:10 Scenario 4: follow-up and proactive check (50 s)
Click **📨 Follow up**:
*My landlord hasn't fixed the leaking tap for 10 days. Follow up with him.*

Open **📅 Calendar & Tasks** and expand the message under **📨 Outbox**.
"It drafted the follow-up to my landlord and cited the repair clause it found in my lease."

Back on **💬 Assistant**, click **🔎 Daily check**:
*Run your daily check: what's due soon, what's at risk, and act on it.*

"This is the proactive part. It reviews everything that's coming up, with the right days, so tomorrow's meeting is 'tomorrow', and it remembers that I rejected the insurance instead of asking me again."

## 6:00 Wrap-up (30 s)
Return to the dashboard header and stat cards.

"So LifeOps understands, acts, negotiates and learns, with me approving the risky steps and every decision logged. Next, we'd connect real calendar and payment APIs, through MCP, and add a scheduler so the daily check runs on its own every morning. Thanks for watching."

### Tips
* If Gemini returns a quota error, wait a minute or switch the model in the sidebar, then re-run the prompt.
* The model's wording changes from run to run, which is normal for an LLM agent. Narrate what it did, not the exact text, and adjust a line if it chose differently (for example a different dentist time).
* Do one full practice run, then **Reset demo data** before the real recording.
