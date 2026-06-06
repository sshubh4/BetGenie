-- Create bets table that references users
CREATE TABLE IF NOT EXISTS bets (
    id BIGSERIAL PRIMARY KEY,
    clerk_user_id VARCHAR(255) NOT NULL REFERENCES users(clerk_user_id),
    sport VARCHAR(50) NOT NULL,
    matchup TEXT NOT NULL,
    pick TEXT NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    odds VARCHAR(20),
    status VARCHAR(20) DEFAULT 'pending', -- pending, won, lost
    placed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    settled_at TIMESTAMP WITH TIME ZONE,
    payout DECIMAL(10,2),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_bets_clerk_user_id ON bets(clerk_user_id);
CREATE INDEX IF NOT EXISTS idx_bets_status ON bets(status);
CREATE INDEX IF NOT EXISTS idx_bets_placed_at ON bets(placed_at); 