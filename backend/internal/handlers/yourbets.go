package handlers

import (
	"encoding/json"
	"net/http"
)

type UserBet struct {
	ID       int     `json:"id"`
	Pick     string  `json:"pick"`
	Matchup  string  `json:"matchup"`
	Sport    string  `json:"sport"`
	Amount   float64 `json:"amount"`
	Status   string  `json:"status"`
	Odds     string  `json:"odds"`
	Date     string  `json:"date"`
}

func YourBets(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case "GET":
		getUserBets(w, r)
	case "POST":
		// Could add functionality to save a bet
		http.Error(w, "POST not implemented yet", http.StatusNotImplemented)
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

func getUserBets(w http.ResponseWriter, r *http.Request) {
	// TODO: Get user ID from Clerk JWT and query their bets from database
	// For now, return empty array since frontend uses Redux store
	
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode([]UserBet{})
}

