"""MemoryArena roles for task selection, collaboration, and structured memory."""

import itertools
from copy import deepcopy

from PrePrune.prompt.common import get_combine_materials
from PrePrune.prompt.prompt_set import PromptSet
from PrePrune.prompt.prompt_set_registry import PromptSetRegistry


critical_role = []

# Insertion order determines the stable memoryarena_<index> agent IDs.
ROLE_LABEL = {
    "Task Dependency Analyst": (
        "Decomposes multi-session tasks, resolves references to earlier results, "
        "and tracks prerequisite steps, entities, and changing constraints."
    ),
    "Memory Analyst": (
        "Selects relevant facts from supplied session history, tracks their sources "
        "and scope, and distinguishes observations from tentative prior answers."
    ),
    "Mathematical Reasoner": (
        "Solves linked mathematical derivations using definitions, assumptions, "
        "and applicable results from preceding proof steps."
    ),
    "Physical Reasoner": (
        "Solves physics problems through physical laws, dimensional analysis, "
        "boundary conditions, and consistent reuse of earlier derivations."
    ),
    "Travel Planner": (
        "Constructs group itineraries satisfying traveler dependencies, dates, "
        "budgets, transportation, accommodation, and shared activity constraints."
    ),
    "Search Analyst": (
        "Resolves progressive information-seeking tasks by linking entities and "
        "evidence across queries, assessing sources, and identifying missing facts."
    ),
    "Shopping Planner": (
        "Selects compatible products and bundles by matching requested attributes, "
        "budgets, quantities, and dependencies on earlier product choices."
    ),
    "Inspector": (
        "Checks proposed answers against current constraints and supplied history, "
        "detecting contradictions, unsupported claims, and invalid dependency reuse."
    ),
}

COMMON_CONSTRAINT = (
    "Use only the current task, supplied background, available observations, and "
    "explicitly supplied memory from the same task group. If no memory is supplied, "
    "solve from the available information without inventing prior sessions. "
    "Treat prior agent answers as tentative unless supported by evidence. "
    "Respect session order and explicit updates to earlier constraints. "
    "Do not claim to have searched, executed tools, booked trips, or purchased items "
    "without an actual tool observation. Identify missing evidence when it matters. "
    "Follow the current task's requested answer or action format."
)

ROLE_DESCRIPTION = {
    role: f"You are a {role}. {description} {COMMON_CONSTRAINT}"
    for role, description in ROLE_LABEL.items()
}
ROLE_NUM = {role: 1 for role in ROLE_LABEL}
roles = itertools.cycle(ROLE_LABEL)

SPECIALISTS = (
    "Mathematical Reasoner", "Physical Reasoner", "Travel Planner",
    "Search Analyst", "Shopping Planner",
)
ROLE_CONNECTION = [
    ("Task Dependency Analyst", "Memory Analyst"),
    ("Memory Analyst", "Task Dependency Analyst"),
    ("Inspector", "Task Dependency Analyst"),
    ("Inspector", "Memory Analyst"),
] + [
    edge for role in SPECIALISTS for edge in (
        ("Task Dependency Analyst", role), ("Memory Analyst", role),
        (role, "Inspector"), ("Inspector", role),
    )
]

Knowledge = {
    role: {
        "profile": {"role": role, "focus": description},
        "working_memory": {
            "task_group_id": "", "session_id": "", "session_facts": [],
            "source_sessions": [], "active_constraints": [],
            "prior_results": [], "unresolved_dependencies": [],
        },
        "knowledge": {"reusable_methods": [], "applicability_conditions": []},
        "reflection": {"contradictions": [], "unsupported_claims": [], "corrections": []},
    }
    for role, description in ROLE_LABEL.items()
}


@PromptSetRegistry.register('memoryarena')
class MemoryArenaPromptSet(PromptSet):
    @staticmethod
    def get_role():
        return next(roles)

    @staticmethod
    def get_constraint(role):
        return ROLE_DESCRIPTION[role]

    @staticmethod
    def get_analyze_constraint(role):
        return MemoryArenaPromptSet.get_constraint(role)

    def get_description(self, role):
        return ROLE_DESCRIPTION[role]

    def split_role_label(self):
        return list(ROLE_LABEL), list(ROLE_LABEL.values())

    def split_critical_role_label(self):
        return [], []

    def get_role_num(self):
        return dict(ROLE_NUM)

    def get_role_connection(self):
        return list(ROLE_CONNECTION)

    def get_conclude_knowledge_format(self):
        return deepcopy(Knowledge)

    def conclude_knowledge_format(self, role):
        return deepcopy(Knowledge[role])

    @staticmethod
    def get_format():
        return "natural language"

    @staticmethod
    def get_answer_prompt(question, role="Task Dependency Analyst"):
        return f"Current task:\n{question}\n\nRole focus: {ROLE_LABEL[role]}"

    @staticmethod
    def get_decision_role():
        return "You are the final decision-maker for the current MemoryArena session."

    @staticmethod
    def get_decision_constraint():
        return (
            "Combine the agents' supported findings, resolve conflicting proposals "
            "against current requirements, and produce the requested answer or plan. "
            "Agreement between agents alone does not verify a claim. "
            + COMMON_CONSTRAINT
        )

    @staticmethod
    def get_decision_few_shot():
        return ""

    @staticmethod
    def get_query_prompt(question):
        return f"Identify missing facts and relevant prior-session dependencies:\n{question}"

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return f"Extract supported facts relevant to {query}, retaining their source.\nFile:\n{file}"

    @staticmethod
    def get_websearch_prompt(question, query):
        return f"Propose search queries for this information need; do not invent results.\nTask: {question}\nNeed: {query}"

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return (
            f"Task: {question}\nQuery: {query}\nSearch observations:\n{results}\n"
            "Summarize relevant supported facts with source attribution and flag conflicts. "
            "If none are relevant, respond: No useful information from WebSearch"
        )

    @staticmethod
    def get_reflect_prompt(question, answer):
        return f"Check the answer's dependencies, evidence, and constraints.\nTask: {question}\nAnswer: {answer}"

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"Revise the solution using the supplied feedback.\nTask: {question}\nSolution: {solution}\nFeedback: {feedback}"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return f"Identify a counterexample or unsupported assumption in this task:\n{question}"

    @staticmethod
    def get_combine_materials(materials):
        return get_combine_materials(materials, avoid_vague=False)


@PromptSetRegistry.register('memoryarena_mathphys')
class MemoryArenaMathPhysPromptSet(MemoryArenaPromptSet):
    """Math/physics-only pool; keeps shared memory and verification roles."""

    ALLOWED_ROLES = (
        "Task Dependency Analyst", "Memory Analyst", "Mathematical Reasoner",
        "Physical Reasoner", "Inspector",
    )

    def split_role_label(self):
        return ([role for role in self.ALLOWED_ROLES],
                [ROLE_LABEL[role] for role in self.ALLOWED_ROLES])

    def get_role_num(self):
        return {role: ROLE_NUM[role] for role in self.ALLOWED_ROLES}

    def get_conclude_knowledge_format(self):
        return {role: deepcopy(Knowledge[role]) for role in self.ALLOWED_ROLES}

    def conclude_knowledge_format(self, role):
        if role not in self.ALLOWED_ROLES:
            raise KeyError(role)
        return deepcopy(Knowledge[role])

    def get_role_connection(self):
        allowed = set(self.ALLOWED_ROLES)
        return [edge for edge in ROLE_CONNECTION
                if edge[0] in allowed and edge[1] in allowed]

    @staticmethod
    def get_file_analysis_prompt(query, file):
        return f"Extract supported facts relevant to {query}, retaining their source.\nFile:\n{file}"

    @staticmethod
    def get_websearch_prompt(question, query):
        return f"Propose search queries for this information need; do not invent results.\nTask: {question}\nNeed: {query}"

    @staticmethod
    def get_distill_websearch_prompt(question, query, results):
        return (
            f"Task: {question}\nQuery: {query}\nSearch observations:\n{results}\n"
            "Summarize relevant supported facts with source attribution and flag conflicts. "
            "If none are relevant, respond: No useful information from WebSearch"
        )

    @staticmethod
    def get_reflect_prompt(question, answer):
        return f"Check the answer's dependencies, evidence, and constraints.\nTask: {question}\nAnswer: {answer}"

    @staticmethod
    def get_react_prompt(question, solution, feedback):
        return f"Revise the solution using the supplied feedback.\nTask: {question}\nSolution: {solution}\nFeedback: {feedback}"

    @staticmethod
    def get_adversarial_answer_prompt(question):
        return f"Identify a counterexample or unsupported assumption in this task:\n{question}"

    @staticmethod
    def get_select_best(question, answers, constraint):
        candidates = "\n".join(f"{i + 1}. {answer}" for i, answer in enumerate(answers))
        return (
            f"Task: {question}\nCandidates:\n{candidates}\nConstraints: {constraint}\n"
            "Select the best-supported candidate satisfying the task. "
            "If all candidates fail, explain the unresolved issue."
        )

    @staticmethod
    def get_self_consistency(question, answers, constraint):
        return MemoryArenaPromptSet.get_select_best(question, answers, constraint)

    @staticmethod
    def get_combine_materials(materials):
        return get_combine_materials(materials, avoid_vague=False)
