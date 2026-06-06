package handlers

import (
	"encoding/json"
	"log"
	"net/http"
)

func ClerkWebhookHandler(w http.ResponseWriter, r *http.Request) {
	// Simple webhook handler that just logs and responds
	log.Printf("Received Clerk webhook: %s", r.Method)
	
	// Read the body to prevent broken pipe errors
	var payload map[string]interface{}
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		log.Printf("Error reading webhook payload: %v", err)
	}
	
	// Log the event type if available
	if eventType, ok := payload["type"].(string); ok {
		log.Printf("Clerk webhook event type: %s", eventType)
	}
	
	// TODO: Process user creation/updates with proper database connection
	// For now, just acknowledge receipt
	
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]string{
		"status": "received",
	})
} 