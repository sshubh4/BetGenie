import requests as req


Bookies = {"fanduel","draftkings","betmgm",
"betrivers","betfair","bet365","caesars"}

#Scrape loop through
# if get_arbitrage_percentage(booka,bookb) > threshold:
#     # Process arbitrage opportunity


def get_arbitrage_percentage(odds1, odds2):
    """Calculate arbitrage percentage between two odds."""
    inv_sum = (1 / odds1) + (1 / odds2)
    return inv_sum


def arbitrage_calculator(odds, total_stake):
    inv_sum = sum(1 / o for o in odds)
    
    if inv_sum >= 1:
        print("❌ No arbitrage opportunity.")
        return

    roi = (1 / inv_sum - 1) * 100
    print(f"✅ Arbitrage found! ROI: {roi:.2f}%")

    stakes = [(total_stake / o) / inv_sum for o in odds]
    total_return = stakes[0] * odds[0]  # all returns are equal

    print("\n📊 Bet Breakdown:")
    for i, (o, s) in enumerate(zip(odds, stakes), 1):
        print(f"  Outcome {i}: Bet ${s:.2f} at odds {o}")

    print(f"\n💰 Guaranteed Return: ${total_return:.2f}")
    print(f"📈 Profit: ${total_return - total_stake:.2f}")


# Example usage
if __name__ == "__main__":
    # Example: Two-way arbitrage
    odds = [2.0, 2.1]  # Decimal odds
    total_stake = 100
    arbitrage_calculator(odds, total_stake)
