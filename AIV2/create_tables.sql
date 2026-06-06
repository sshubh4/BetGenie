-- BetGenie Database Schema
-- Run this in your Supabase SQL editor or PostgreSQL database

-- AI Picks table
CREATE TABLE IF NOT EXISTS aipicks (
    id SERIAL PRIMARY KEY,
    sport VARCHAR(50) NOT NULL,
    matchup TEXT NOT NULL,
    pick TEXT NOT NULL,
    confidence INTEGER NOT NULL CHECK (confidence >= 0 AND confidence <= 100),
    odds VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Safe Picks table  
CREATE TABLE IF NOT EXISTS safepicks (
    id SERIAL PRIMARY KEY,
    sport VARCHAR(50) NOT NULL,
    matchup TEXT NOT NULL,
    pick TEXT NOT NULL,
    confidence INTEGER NOT NULL CHECK (confidence >= 0 AND confidence <= 100),
    odds VARCHAR(20) NOT NULL,
    historical_win_rate INTEGER NOT NULL CHECK (historical_win_rate >= 0 AND historical_win_rate <= 100),
    date DATE NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Discrepancies/Arbitrage Opportunities table
CREATE TABLE IF NOT EXISTS discrepancies (
    id SERIAL PRIMARY KEY,
    event TEXT NOT NULL,
    booka VARCHAR(100) NOT NULL,
    bookaoddss VARCHAR(20) NOT NULL,
    bookb VARCHAR(100) NOT NULL,
    bookboddss VARCHAR(20) NOT NULL,
    edge VARCHAR(20) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- User profiles table (if needed)
CREATE TABLE IF NOT EXISTS profiles (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name TEXT,
    email VARCHAR(255) UNIQUE,
    avatar_url TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_aipicks_date ON aipicks(date DESC);
CREATE INDEX IF NOT EXISTS idx_aipicks_confidence ON aipicks(confidence DESC);
CREATE INDEX IF NOT EXISTS idx_safepicks_date ON safepicks(date DESC);
CREATE INDEX IF NOT EXISTS idx_safepicks_confidence ON safepicks(confidence DESC);
CREATE INDEX IF NOT EXISTS idx_discrepancies_created ON discrepancies(created_at DESC);

-- Insert some sample data for testing
INSERT INTO aipicks (sport, matchup, pick, confidence, odds, date) VALUES 
('NFL', 'Chiefs @ Bills', 'Chiefs ML', 78, '-150', CURRENT_DATE),
('NBA', 'Lakers @ Warriors', 'Lakers +3.5', 72, '-110', CURRENT_DATE),
('MLB', 'Yankees @ Red Sox', 'Over 9.5', 65, '+105', CURRENT_DATE)
ON CONFLICT DO NOTHING;

INSERT INTO safepicks (sport, matchup, pick, confidence, odds, historical_win_rate, date) VALUES 
('NBA', 'Warriors @ Rockets', 'Warriors ML', 95, '-600', 98, CURRENT_DATE),
('NFL', 'Chiefs @ Jets', 'Chiefs ML', 92, '-500', 96, CURRENT_DATE)
ON CONFLICT DO NOTHING;

INSERT INTO discrepancies (event, booka, bookaoddss, bookb, bookboddss, edge) VALUES 
('Celtics @ Heat', 'DraftKings', '+150', 'FanDuel', '-140', '3.2%'),
('Cowboys @ Giants', 'BetMGM', '-200', 'Caesars', '+180', '2.8%')
ON CONFLICT DO NOTHING; 