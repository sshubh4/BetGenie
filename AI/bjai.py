import sys

def get_num_decks():
    while True:
        try:
            decks = input("Enter number of decks (e.g. 6) [default 1]: ").strip()
            if decks == "":
                return 1
            n = int(decks)
            if n <= 0:
                raise ValueError
            return n
        except ValueError:
            print("Please enter a positive integer for number of decks.")


def value_count(card_rank):
    """
    Hi-Lo card counting values:
      2-6: +1, 7-9: 0, 10-A: -1
    """
    if card_rank in ['2', '3', '4', '5', '6']:
        return 1
    if card_rank in ['10', 'J', 'Q', 'K', 'A']:
        return -1
    return 0


def main():
    # Number of decks
    num_decks = get_num_decks()

    # Ranks and initial deck
    ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']
    deck = {rank: 4 * num_decks for rank in ranks}
    running_count = 0

    print(f"Tracking {num_decks} deck(s) — {sum(deck.values())} cards total")
    print("Commands: enter seen cards (e.g. 'A 10 K'), 'reset' to reshuffle, 'exit' to quit")

    while True:
        remaining = sum(deck.values())
        # Auto-reset if deck empty
        if remaining == 0:
            print("\nShoe exhausted — reshuffling and resetting count.\n")
            deck = {rank: 4 * num_decks for rank in ranks}
            running_count = 0
            remaining = sum(deck.values())

        # Calculate counts
        decks_remaining = remaining / 52
        true_count = running_count / decks_remaining if decks_remaining > 0 else 0

        # Header info
        print(f"\nRemaining cards: {remaining}")
        print(f"Running count: {running_count}")
        print(f"True count:    {true_count:.2f}")

        # Next-card probabilities (original per-card percentages)
        print("Next-card probabilities:")
        for rank in ranks:
            prob = deck[rank] / remaining if remaining > 0 else 0
            print(f"  {rank:>2}: {prob*100:5.2f}% ({deck[rank]} cards)")

        # Compute ten-value probability for betting edge
        tens_count = sum(deck[r] for r in ['10','J','Q','K'])
        tens_prob = tens_count / remaining if remaining else 0

        # Betting suggestion based on true count and shoe richness
        suggestion = "Bet MIN (no advantage)"
        if tens_prob > (16/52):
            suggestion = "OVERBET Ten-Rich Shoe"
        elif true_count >= 3:
            suggestion = "Bet MAX (strong advantage)"
        elif true_count >= 2:
            suggestion = "Bet BIG (positive advantage)"
        elif true_count >= 1:
            suggestion = "Bet MEDIUM (slight advantage)"
        print(f"Betting suggestion: {suggestion}")

        # Input seen cards
        user_input = input("\nSeen cards> ").strip()
        if not user_input:
            continue
        cmd = user_input.lower()
        if cmd == 'exit':
            print("Goodbye!")
            sys.exit(0)
        if cmd == 'reset':
            deck = {rank: 4 * num_decks for rank in ranks}
            running_count = 0
            print("Shoe and count reset.")
            continue

        # Process cards
        for entry in user_input.split():
            tok = entry.upper().rstrip('SHDC')
            if tok not in deck:
                print(f"Warning: Unrecognized rank '{entry}'")
                continue
            if deck[tok] > 0:
                deck[tok] -= 1
                running_count += value_count(tok)
            else:
                print(f"No remaining '{tok}' cards to remove.")

if __name__ == '__main__':
    main()
