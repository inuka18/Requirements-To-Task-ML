
from nlp.requirement_classifier_ml import RequirementClassifierML
from nlp.requirement_classifier import classify_requirement


class HybridRequirementClassifier:

    def __init__(self):
        self.ml_classifier = RequirementClassifierML()
        self.ml_classifier.load()

    def classify(self, requirement):

        ml_result = self.ml_classifier.predict(requirement)
        rule_result = classify_requirement(requirement)

        ml_category = ml_result["category"]
        rule_category = rule_result["category"]
        confidence = ml_result["confidence"]

        rule_has_match = rule_category != "generic"

        if not rule_has_match:
            agreement_status = "no_rule_match"
        elif ml_category == rule_category:
            agreement_status = "agreement"
        else:
            agreement_status = "conflict"

        if agreement_status == "conflict":
            review_status = "human_review_required"
            final_category = None

        elif confidence < 0.60:
            review_status = "human_review_required"
            final_category = ml_category

        elif confidence < 0.80:
            review_status = "accepted_with_warning"
            final_category = ml_category

        else:
            review_status = "accepted"
            final_category = ml_category

        return {
            "requirement": requirement,
            "ml_category": ml_category,
            "ml_confidence": confidence,
            "rule_category": rule_category,
            "agreement_status": agreement_status,
            "final_category": final_category,
            "suggested_category": ml_category,
            "review_status": review_status,
            "method": "Hybrid ML + Rule-Based"
        }
