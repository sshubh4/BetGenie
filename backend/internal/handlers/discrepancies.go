package handlers

import (
	"encoding/json"
	"log"
	"net/http"
	"github.com/jswax/BetGenie/internal/db"
)

type Discrepancy struct{
	Event string `json:"event"`
	BookA string `json:"bookA"`
	BookAOdds string `json:"bookAOdds"`
	BookB string `json:"bookB"`
	BookBOdds string `json:"bookBOdds"`
	Edge string `json:"edge"`
}

// Discrepancies handles both GET and POST requests for discrepancies
func Discrepancies(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case "GET":
		getDiscrepancies(w, r)
	case "POST":
		addDiscrepancy(w, r)
	default:
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
	}
}

func getDiscrepancies(w http.ResponseWriter, r *http.Request) {
	// Query discrepancies from database
	query := `
		SELECT event, booka, bookaoddss, bookb, bookboddss, edge 
		FROM discrepancies 
		ORDER BY edge DESC
	`
	
	if db.Pool == nil {
		// No database connection - return empty array
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]Discrepancy{})
		return
	}

	// Use smart query with retry logic
	rows, err := db.QueryWithRetry(r.Context(), query)
	if err != nil {
		log.Printf("Database query error: %v", err)
		// Return empty array instead of error for better UX
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode([]Discrepancy{})
		return
	}
	defer rows.Close()

	var discrepancies []Discrepancy
	for rows.Next() {
		var disc Discrepancy
		err := rows.Scan(&disc.Event, &disc.BookA, &disc.BookAOdds, 
			&disc.BookB, &disc.BookBOdds, &disc.Edge)
		if err != nil {
			log.Printf("Row scan error: %v", err)
			continue
		}
		discrepancies = append(discrepancies, disc)
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(discrepancies)
}

func addDiscrepancy(w http.ResponseWriter, r *http.Request) {
	var newDiscrepancy Discrepancy
	if err := json.NewDecoder(r.Body).Decode(&newDiscrepancy); err != nil {
		log.Println("Invalid request body:", err)
		http.Error(w, "Invalid JSON body", http.StatusBadRequest)
		return
	}

	// Insert into database with smart retry logic
	query := `
		INSERT INTO discrepancies (event, booka, bookaoddss, bookb, bookboddss, edge) 
		VALUES ($1, $2, $3, $4, $5, $6)
	`
	
	err := db.ExecuteWithRetry(r.Context(), query, 
		newDiscrepancy.Event, newDiscrepancy.BookA, newDiscrepancy.BookAOdds,
		newDiscrepancy.BookB, newDiscrepancy.BookBOdds, newDiscrepancy.Edge)
	if err != nil {
		log.Printf("Database insert error: %v", err)
		http.Error(w, "Failed to insert discrepancy", http.StatusInternalServerError)
		return
	}

	w.WriteHeader(http.StatusCreated)
	json.NewEncoder(w).Encode(map[string]string{"message": "Discrepancy added successfully"})
}

