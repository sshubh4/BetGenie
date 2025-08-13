package handlers

import (
	"encoding/json"
	"log"
	"net/http"
	"time"
	"github.com/jswax/BetGenie/internal/db"
)

type SafePick struct {
	Sport              string `json:"sport"`
	Matchup            string `json:"matchup"`
	Pick               string `json:"pick"`
	Confidence         int    `json:"confidence"`
	Odds               string `json:"odds"`
	HistoricalWinRate  int    `json:"historical_win_rate"`
	Date               time.Time `json:"date"`
}

// Safepicks handles both GET and POST requests for safe picks
func Safepicks(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case "GET":
		getSafepicks(w, r)
	case "POST":
		addSafepick(w, r)
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

func getSafepicks(w http.ResponseWriter, r *http.Request) {
	// Query safe picks from database
	query := `
		SELECT sport, matchup, pick, confidence, odds, historical_win_rate, date 
		FROM safepicks 
		ORDER BY confidence DESC, historical_win_rate DESC
	`
	
	if db.Pool == nil {
		// No database connection - return empty array
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]SafePick{})
		return
	}

	// Use smart query with retry logic
	rows, err := db.QueryWithRetry(r.Context(), query)
	if err != nil {
		log.Printf("Database query error: %v", err)
		// Return empty array instead of error for better UX
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]SafePick{})
		return
	}
	defer rows.Close()

	var picks []SafePick
	for rows.Next() {
		var pick SafePick
		err := rows.Scan(&pick.Sport, &pick.Matchup, &pick.Pick, &pick.Confidence, 
			&pick.Odds, &pick.HistoricalWinRate, &pick.Date)
		if err != nil {
			log.Printf("Row scan error: %v", err)
			continue
		}
		picks = append(picks, pick)
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(picks)
}

func addSafepick(w http.ResponseWriter, r *http.Request) {
	var newPick SafePick
	if err := json.NewDecoder(r.Body).Decode(&newPick); err != nil {
		log.Println("Invalid request body:", err)
		http.Error(w, "Invalid JSON body", http.StatusBadRequest)
		return
	}

	// Insert into database with smart retry logic
	query := `
		INSERT INTO safepicks (sport, matchup, pick, confidence, odds, historical_win_rate, date) 
		VALUES ($1, $2, $3, $4, $5, $6, $7)
	`
	
	err := db.ExecuteWithRetry(r.Context(), query, 
		newPick.Sport, newPick.Matchup, newPick.Pick, newPick.Confidence, 
		newPick.Odds, newPick.HistoricalWinRate, newPick.Date)
	if err != nil {
		log.Printf("Database insert error: %v", err)
		http.Error(w, "Failed to insert safe pick", http.StatusInternalServerError)
		return
	}

	w.WriteHeader(http.StatusCreated)
	json.NewEncoder(w).Encode(map[string]string{"message": "Safe pick added successfully"})
}

