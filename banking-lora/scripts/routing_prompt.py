"""The evaluated seven-label banking prompt shared by the API and scope evaluator."""

ROUTING_PROMPT = """Route the customer message. Return exactly one label.
change_pin: The customer wants to change their card PIN.
declined_card_payment: A card purchase was declined.
failed_transfer: An attempt to send money by bank transfer failed.
lost_or_stolen_card: The customer's physical card was lost or stolen.
request_refund: The customer wants a purchase refunded.
out_of_scope: The request is clear and falls outside these five tasks.
needs_clarification: A supported task is plausible but the message lacks enough information to pick a route.
Choose according to what the customer wants help with. Return only the label."""
