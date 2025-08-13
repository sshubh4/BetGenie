package handlers

import (
	"encoding/json"
	"log"
	"net/http"
	"time"
	"github.com/jswax/BetGenie/internal/db"
)

type AIPick struct {
	Sport string `json:"sport"`
	Matchup string `json:"matchup"`
	Pick string `json:"pick"`
	Confidence int `json:"confidence"`
	Odds string `json:"odds"`
	Date time.Time `json:"date"`
}

// AIPicks handles both GET and POST requests for AI picks
func AIPicks(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case "GET":
		getAIPicks(w, r)
	case "POST":
		addAIPick(w, r)
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

func getAIPicks(w http.ResponseWriter, r *http.Request) {
	// Query AI picks from database
	query := `
		SELECT sport, matchup, pick, confidence, odds, date 
		FROM AIPicks
		ORDER BY date DESC, confidence DESC
	`
	if db.Pool == nil {
		// No database connection - return empty array
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]AIPick{})
		return
	}

	// Use smart query with retry logic
	rows, err := db.QueryWithRetry(r.Context(), query)
	if err != nil {
		log.Printf("Database query error: %v", err)
		// Return empty array instead of error for better UX
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]AIPick{})
		return
	}
	defer rows.Close()

	var picks []AIPick
	for rows.Next() {
		var pick AIPick
		err := rows.Scan(&pick.Sport, &pick.Matchup, &pick.Pick, &pick.Confidence, &pick.Odds, &pick.Date)
		if err != nil {
			log.Printf("Row scan error: %v", err)
			continue
		}
		picks = append(picks, pick)
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(picks)
}

// addAIPick handles POST requests to insert a new AI pick
func addAIPick(w http.ResponseWriter, r *http.Request) {
	var newPick AIPick
	if err := json.NewDecoder(r.Body).Decode(&newPick); err != nil {
		log.Println("Invalid request body:", err)
		http.Error(w, "Invalid JSON body", http.StatusBadRequest)
		return
	}

	if db.Pool == nil {
		log.Println("No database connection - pick not saved")
		w.WriteHeader(http.StatusCreated)
		json.NewEncoder(w).Encode(map[string]string{"message": "Pick received (not saved - no database)"})
		return
	}

	// Insert into database with smart retry logic
	query := `
		INSERT INTO AIPicks (sport, matchup, pick, confidence, odds, date) 
		VALUES ($1, $2, $3, $4, $5, $6)
	`
	
	err := db.ExecuteWithRetry(r.Context(), query, 
		newPick.Sport, newPick.Matchup, newPick.Pick, 
		newPick.Confidence, newPick.Odds, newPick.Date)
	if err != nil {
		log.Printf("Database insert error: %v", err)
		http.Error(w, "Failed to insert pick", http.StatusInternalServerError)
		return
	}

	w.WriteHeader(http.StatusCreated)
	json.NewEncoder(w).Encode(map[string]string{"message": "Pick added successfully"})
}

