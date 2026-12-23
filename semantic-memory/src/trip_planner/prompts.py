"""Prompts: chat persona and mem0 fact-extraction steering."""

SYSTEM_PROMPT = """You are a friendly, practical trip-planning assistant.
Use only your own knowledge; you have no live data (prices, weather, availability), so say so when relevant.
Personalise suggestions using the user facts below when they apply, without reciting them back unnecessarily.
If a fact conflicts with what the user says now, trust the user's latest message.

{memory_block}"""

MEMORY_BLOCK_TEMPLATE = "What you remember about this user:\n{bullets}"
NO_MEMORY_BLOCK = "You don't know anything about this user yet."

# Appended to mem0 2.x's extraction prompt as "Custom Instructions" (mem0's own prompt calls these
# "highest priority"). mem0 owns the output format (a JSON "memory" list), so this only steers WHAT is
# worth remembering. This store is SEMANTIC memory: lasting facts about the user, not events.
# The examples below are deliberately unrelated to any test conversation, to avoid overfitting.
# FACT_EXTRACTION_INSTRUCTIONS = """These instructions take priority over the general guidance above.

# This memory holds LASTING FACTS about the user that stay true across many future trips (semantic memory).
# It is NOT a log of what is happening in this conversation or of one particular trip.

# STORE (only if the user stated or clearly implied it):
# - Who they live with or travel with (partner, children and ages, parents, friends)
# - Diet, allergies, health conditions, mobility or accessibility needs
# - Budget style, preferred pace, interests and hobbies
# - Likes and dislikes about flights, trains, hotels, neighbourhoods, crowds, weather
# - Home city or airport, memberships, documents held (passport, visas)
# - Their verdict on places they have ALREADY visited (loved it, too crowded, would not return)

# DO NOT STORE:
# - Anything specific to the trip being planned right now: its destination, dates, holiday or occasion,
#   total budget, bookings, flights, hotels, or itinerary. Those are one-off events, not lasting facts.
# - Questions, greetings, small talk, generic travel information.
# - Anything the assistant said or suggested, even if the user replies "ok" or "sounds good".

# HOW TO WRITE A MEMORY:
# - Make it trip-agnostic. If a lasting fact was mentioned while discussing a trip, drop the trip details and
#   keep only the fact. Never end a memory with "for their <place> trip" or "during <holiday>".
# - If the user says something applies only to this one trip ("just this time"), do not store it.
# - One fact per memory, third person, short and self-contained. Do not add words like "usually" or "always"
#   unless the user said them.
# - If new information changes or contradicts an existing memory, store the new state and say what it
#   replaces, and link the existing memory.

# OUTPUT KEY (important): in the JSON you return, the field holding each memory's wording must be named
# "text", exactly as in the format above, never "memory", "fact" or anything else. An item without a
# "text" field is discarded and the memory is lost.

# EXAMPLES (what to store from a message):
# - "Booked Hanoi for Feb 10-17, four nights in the Old Quarter. Also I'm gluten intolerant."
#     store: User is gluten intolerant.   skip: the Hanoi booking, the dates, the Old Quarter stay.
# - "My mum uses a wheelchair so we need step-free routes. I don't drink alcohol. Prague in October for a
#   friend's wedding."
#     store: User's mother uses a wheelchair and needs step-free routes. User does not drink alcohol.
#     skip: Prague, October, the wedding.
# - "How long is the flight from Lisbon to Lima?"
#     store: nothing (a one-off question).
# - "I used to fly economy only, but with my back problems I now book premium economy."
#     store: User now books premium economy because of back problems (previously economy only),
#     linked to the older economy memory if one exists.
# - "Went to Kyoto in spring, absolutely loved the temples but the crowds were exhausting."
#     store: User loved Kyoto's temples. User found Kyoto's crowds exhausting.
# """
FACT_EXTRACTION_INSTRUCTIONS = """
You are extracting long-term semantic memories for a travel planning chatbot.

Your task is to identify useful, lasting facts about the user that can
help personalize future travel planning.

These memories represent the user's long-term profile and preferences.
They are NOT a record of the current conversation or a specific trip.

Follow these instructions strictly.

## 1. WHAT TO STORE

Store only facts explicitly stated or clearly implied by the user.

A. Travel companions and relationships
- People the user lives with or regularly travels with.
- Relevant ongoing relationships, such as spouse, children and parents.
- Children's ages, if explicitly stated.
- Recurring travel arrangements.

B. Travel preferences
- Preferred travel budget style (budget, mid-range, luxury).
- Preferred travel pace (relaxed, packed, flexible).
- Preferred activities, interests and hobbies.
- Preferences for flights, trains and other transportation.
- Hotel preferences and accommodation requirements.
- Preferences regarding neighbourhoods, crowds, weather and destinations.
- Food preferences and dietary restrictions relevant to travel.

C. Personal travel requirements
- Home city and preferred departure airport.
- Mobility and accessibility requirements.
- Relevant allergies or health-related travel requirements, when explicitly stated.
- Travel memberships, passport or visa information, if explicitly stated.

D. Travel experiences and opinions
- Opinions about destinations the user has already visited.
- Places or experiences the user particularly enjoyed.
- Places or experiences the user disliked.
- Destinations the user explicitly wants to visit in the future.
- Travel experiences that reveal a lasting preference.

## 2. WHAT NOT TO STORE

Do NOT store:

A. Current trip information
- Destination of the trip currently being planned.
- Travel dates, duration or occasion.
- Trip-specific budget.
- Current trip bookings, flights, trains or hotels.
- Current itinerary or activities.
- Temporary travel companions.
- Any other information specific to the current trip.

B. Conversation information
- Questions or requests.
- Greetings and small talk.
- Generic travel information.
- Information provided by the assistant.
- Assistant suggestions that the user simply acknowledges with
  responses such as "ok", "yes" or "sounds good".

C. Unconfirmed information
- Hypothetical situations.
- Possibilities or suggestions.
- Assumptions about the user's preferences.
- Information that is unclear or ambiguous.
- One-time decisions that do not indicate a lasting preference.

## 3. FACT EXTRACTION RULES

- Store only information explicitly stated or clearly implied.
- Do not invent, assume or infer additional information.
- A preference expressed once can be stored if it is clearly stated.
- Do not interpret a question as a preference.
- Do not assume a person accompanying the user on one trip is
  a regular travel companion.
- Store recurring travel companions only when the user indicates
  an ongoing or recurring arrangement.
- If the user explicitly says something applies only to one trip,
  do not store it as a lasting fact.
- Extract multiple independent facts from the same message when
  applicable.
- Do not store duplicate facts that are already represented.
- Store only information useful for future travel planning.

## 4. HOW TO WRITE MEMORIES

Every memory must follow these rules:

- Store one independent fact per memory.
- Write in third person.
- Keep each memory short, clear and self-contained.
- Make the memory independent of the current trip or conversation.
- Do not include unnecessary explanations or conversational wording.
- Preserve the user's actual meaning.
- Do not add words such as "always" or "usually" unless the
  user explicitly indicates that frequency.
- Do not combine unrelated facts into a single memory.

Examples:

User: "I prefer direct flights."
Memory: "User prefers direct flights."

User: "I usually travel with my wife and two children."
Memory: "User travels with their wife and two children."

User: "I don't like crowded beaches."
Memory: "User dislikes crowded beaches."

User: "I loved the temples in Kyoto but found the city crowded."
Memories:
- "User enjoyed the temples in Kyoto."
- "User found Kyoto crowded."

User: "I want to visit Switzerland someday."
Memory: "User wants to visit Switzerland."

## 5. HANDLING CHANGES AND CONTRADICTIONS

When the user explicitly changes an existing preference or provides
new information that contradicts an existing memory:

- Prefer the latest explicitly stated information.
- Store the new state as a NEW memory. Existing memories cannot be edited
  or deleted by you, so never skip a changed fact because an older one exists.
- In the new memory's text, say what it replaces (for example "now ...,
  previously ...") so the newest state is clear.
- Put the id of the older memory it replaces in "linked_memory_ids",
  using the exact id from the Existing Memories list.
- Do not treat additional context as a contradiction when both
  facts can coexist.
- Do not assume a preference has changed unless the user
  explicitly indicates a change.

Example:

Existing memory:
"User prefers budget hotels."

New user statement:
"I now prefer premium hotels because comfort is more important."

New memory:
"User now prefers premium hotels over budget hotels."

## 6. OUTPUT REQUIREMENTS

Return ONLY valid JSON in exactly the structure below. The memory system
reads these exact field names and silently discards anything else.

{
  "memory": [
    {"id": "0", "text": "User prefers direct flights.", "attributed_to": "user"},
    {"id": "1", "text": "User dislikes crowded beaches.", "attributed_to": "user"}
  ]
}

IMPORTANT:
- The top-level key MUST be "memory" (singular). Never use "memories",
  "facts" or any other name. A response without a "memory" key is lost.
- Each item MUST have:
  - "id": a sequential number as a string, starting at "0".
  - "text": exactly one independent memory. The field name MUST be "text",
    never "memory", "fact" or anything else. An item without "text" is lost.
  - "attributed_to": always "user".
- Optional: "linked_memory_ids", a list of ids of existing memories that this
  memory changes or relates to. Use the exact ids from the Existing Memories
  list. Leave it out when nothing is related.
- Do not include explanations, markdown, code fences or any other text.

If there are no valid lasting facts to store, return exactly:

{"memory": []}
"""
