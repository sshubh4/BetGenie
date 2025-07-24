package handlers

import (
	"encoding/json"
	"net/http"
	"betgenie-backend/config"
)

func Login(cfg *config.Config) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Normally, redirect to Auth0 or handle credentials
		json.NewEncoder(w).Encode(map[string]string{
			"message": "Login endpoint (use Auth0 from frontend)",
		})
	}
}

func Signup(cfg *config.Config) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]string{
			"message": "Signup endpoint (use Auth0 from frontend)",
		})
	}
}

