"""Annotation rubric for the commerce query complexity taxonomy.

Binary taxonomy:
  SIMPLE  -> a traditional keyword/facet search backend should answer directly.
  COMPLEX -> an LLM-generated "search overview" adds real value on top of results.

The rubric text below is the single source of truth: it is embedded in every
labeling prompt variant and reproduced in the research report.
"""

RUBRIC = """\
You are labeling e-commerce search queries for a query router.

Label SIMPLE when a conventional product-search backend fully serves the intent:
the query names a product, brand, model/SKU, or category, possibly with
directly filterable attributes (size, color, material, gender, price cap).
The user knows what they want; showing a ranked product grid is the complete answer.
Examples:
- "men's shirts"                          (category)
- "nike air max 90 size 11"               (product + attribute)
- "stainless steel dishwasher under $700" (category + filterable attributes)
- "iphone 15 pro max case"                (accessory category, standard filter)
- "wedding dress"                         (canonical category, no inference needed)
- "B08N5WRWNW"                            (exact identifier)

Label COMPLEX when an LLM overview genuinely helps: satisfying the query requires
inference, synthesis, or explanation that a product grid alone does not provide.
Signals (any one suffices):
1. Occasion/context must be translated into product attributes:
   "shirts for a beach wedding in Hawaii in summer", "outfit for job interview tech company"
2. Advice/recommendation intent, incl. superlatives with or without a use case:
   "best vacuum for pet hair", "best headphones", "top rated blender for smoothies"
3. Multi-constraint trade-offs or persona fit:
   "quiet portable generator for camping that can power a CPAP",
   "laptop for college student who games under 800"
4. Comparison between named options: "dyson v15 vs shark stratos"
5. Compatibility/fitment reasoning: "will a 265/70r17 tire fit a stock tacoma",
   "ram upgrade compatible with dell xps 13 9310"
6. Question-form or informational/how-to intent:
   "how to get red wine out of carpet", "what size generator do i need for my house"
7. Gift discovery with recipient inference: "gifts for 10 year old who likes space"
8. Problem/symptom queries where the product is unknown:
   "fix squeaky hardwood floor", "my basement smells musty"

Tie-breakers and edge cases:
- Attribute-stacking alone stays SIMPLE, no matter how many attributes, if every
  token maps to a standard facet ("women's waterproof insulated winter boots size 8 wide").
- A bare superlative ("best coffee maker") is COMPLEX: the intent is advice.
- A price cap alone stays SIMPLE ("tv under 500"); price + use case or persona is
  COMPLEX ("tv under 500 for bright room gaming").
- Occasion words that have become canonical categories stay SIMPLE
  ("wedding dress", "running shoes", "gaming laptop" as a bare category).
  Occasions still needing translation are COMPLEX ("dress for outdoor october wedding guest").
- Nonsense, bare navigational, or empty-intent fragments default to SIMPLE
  (the safe route is the ordinary result page).
- Judge the query as typed by a shopper at a large online retailer; ignore
  whether the retailer actually stocks the item."""
