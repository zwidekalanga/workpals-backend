import re

from app.services.normalization.schemas import DetectedSection, SkillEntry

# Skill taxonomy: cluster → { canonical_name → [aliases] }
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "programming_language": {
        "Python": ["python", "python3", "py"],
        "JavaScript": ["javascript", "js", "ecmascript", "es6", "es2015"],
        "TypeScript": ["typescript", "ts"],
        "Java": ["java"],
        "C#": ["c#", "csharp", "c sharp"],
        "C++": ["c++", "cpp"],
        "C": ["c language"],
        "Go": ["golang"],
        "Rust": ["rust", "rust-lang"],
        "Ruby": ["ruby"],
        "PHP": ["php"],
        "Swift": ["swift"],
        "Kotlin": ["kotlin"],
        "Scala": ["scala"],
        "R": ["r language", "r programming"],
        "SQL": ["sql", "structured query language"],
        "Shell": ["bash", "shell", "zsh", "shell scripting"],
        "Dart": ["dart"],
        "Elixir": ["elixir"],
        "Haskell": ["haskell"],
        "Lua": ["lua"],
        "Perl": ["perl"],
        "Clojure": ["clojure"],
        "Objective-C": ["objective-c", "objc", "obj-c"],
    },
    "framework": {
        "React": ["react", "reactjs", "react.js"],
        "Next.js": ["next.js", "nextjs", "next"],
        "Angular": ["angular", "angularjs"],
        "Vue.js": ["vue", "vue.js", "vuejs"],
        "Svelte": ["svelte", "sveltekit"],
        "Django": ["django"],
        "Flask": ["flask"],
        "FastAPI": ["fastapi", "fast api"],
        "Express": ["express", "express.js", "expressjs"],
        "NestJS": ["nestjs", "nest.js"],
        "Spring": ["spring framework"],
        "Spring Boot": ["spring boot", "springboot"],
        "Ruby on Rails": ["ruby on rails", "rails", "ror"],
        ".NET": [".net", "dotnet", "asp.net", "asp.net core"],
        "Laravel": ["laravel"],
        "Remix": ["remix"],
        "Nuxt.js": ["nuxt", "nuxt.js", "nuxtjs"],
        "Gatsby": ["gatsby"],
        "TailwindCSS": ["tailwind", "tailwindcss", "tailwind css"],
        "Bootstrap": ["bootstrap"],
        "Material UI": ["material ui", "mui", "material-ui"],
        "Chakra UI": ["chakra ui", "chakra", "chakraui"],
    },
    "database": {
        "PostgreSQL": ["postgresql", "postgres", "psql"],
        "MySQL": ["mysql"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "Elasticsearch": ["elasticsearch", "elastic search", "elastic"],
        "DynamoDB": ["dynamodb", "dynamo"],
        "Cassandra": ["cassandra"],
        "SQLite": ["sqlite"],
        "Oracle": ["oracle db", "oracle database"],
        "SQL Server": ["sql server", "mssql", "ms sql"],
        "Neo4j": ["neo4j"],
        "CouchDB": ["couchdb"],
        "Firebase": ["firebase", "firestore"],
        "Supabase": ["supabase"],
    },
    "cloud": {
        "AWS": ["aws", "amazon web services"],
        "GCP": ["gcp", "google cloud", "google cloud platform"],
        "Azure": ["azure", "microsoft azure"],
        "Vercel": ["vercel"],
        "Netlify": ["netlify"],
        "Heroku": ["heroku"],
        "DigitalOcean": ["digitalocean", "digital ocean"],
        "Cloudflare": ["cloudflare"],
    },
    "devops": {
        "Docker": ["docker", "dockerfile"],
        "Kubernetes": ["kubernetes", "k8s"],
        "Terraform": ["terraform"],
        "Ansible": ["ansible"],
        "Jenkins": ["jenkins"],
        "GitHub Actions": ["github actions", "gh actions"],
        "GitLab CI": ["gitlab ci", "gitlab-ci"],
        "CircleCI": ["circleci", "circle ci"],
        "ArgoCD": ["argocd", "argo cd"],
        "Helm": ["helm"],
        "Pulumi": ["pulumi"],
        "Nginx": ["nginx"],
        "Linux": ["linux"],
        "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration", "continuous deployment"],
    },
    "data": {
        "Apache Spark": ["spark", "pyspark", "apache spark"],
        "Apache Kafka": ["kafka", "apache kafka"],
        "Airflow": ["airflow", "apache airflow"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "TensorFlow": ["tensorflow"],
        "PyTorch": ["pytorch"],
        "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
        "dbt": ["dbt"],
        "Snowflake": ["snowflake"],
        "BigQuery": ["bigquery", "big query"],
        "Redshift": ["redshift"],
        "Tableau": ["tableau"],
        "Power BI": ["power bi", "powerbi"],
        "Looker": ["looker"],
    },
    "testing": {
        "Jest": ["jest"],
        "Pytest": ["pytest"],
        "Cypress": ["cypress"],
        "Playwright": ["playwright"],
        "Selenium": ["selenium"],
        "Mocha": ["mocha"],
        "JUnit": ["junit"],
        "Vitest": ["vitest"],
        "Testing Library": ["testing library", "react testing library"],
        "Storybook": ["storybook"],
    },
    "methodology": {
        "Agile": ["agile"],
        "Scrum": ["scrum"],
        "Kanban": ["kanban"],
        "TDD": ["tdd", "test-driven development", "test driven development"],
        "BDD": ["bdd", "behavior-driven development"],
        "DevOps": ["devops"],
        "Microservices": ["microservices", "micro-services"],
        "REST": ["rest", "restful", "rest api"],
        "GraphQL": ["graphql"],
        "gRPC": ["grpc"],
        "Event-Driven": ["event-driven", "event driven", "event sourcing"],
        "Domain-Driven Design": ["ddd", "domain-driven design", "domain driven design"],
    },
    "tools": {
        "Git": ["git"],
        "GitHub": ["github"],
        "GitLab": ["gitlab"],
        "Jira": ["jira"],
        "Confluence": ["confluence"],
        "Slack": ["slack"],
        "Figma": ["figma"],
        "VS Code": ["vs code", "vscode", "visual studio code"],
        "IntelliJ": ["intellij", "intellij idea"],
        "Postman": ["postman"],
        "Datadog": ["datadog"],
        "Grafana": ["grafana"],
        "Prometheus": ["prometheus"],
        "Sentry": ["sentry"],
        "New Relic": ["new relic", "newrelic"],
    },
}

# Disambiguation rules for ambiguous short names
DISAMBIGUATION: dict[str, dict[str, str | dict[str, str] | None]] = {
    "go": {
        # "Go" alone could be the language — check context
        "default": "Go",
        "context_keywords": {
            "golang": "Go",
            "goroutine": "Go",
            "gopher": "Go",
        },
    },
    "spring": {
        "default": "Spring Boot",
        "context_keywords": {
            "spring boot": "Spring Boot",
            "spring framework": "Spring",
        },
    },
    "spark": {
        "default": "Apache Spark",
        "context_keywords": {
            "pyspark": "Apache Spark",
            "apache spark": "Apache Spark",
        },
    },
    "r": {
        "default": None,  # Too ambiguous on its own
        "context_keywords": {
            "r programming": "R",
            "r language": "R",
            "rstudio": "R",
            "cran": "R",
            "tidyverse": "R",
            "ggplot": "R",
        },
    },
    "c": {
        "default": None,  # Too ambiguous on its own
        "context_keywords": {
            "c language": "C",
            "c programming": "C",
            "ansi c": "C",
        },
    },
}

# Sections that indicate "required" vs "preferred" skills
REQUIRED_SECTIONS = {"requirements", "skills", "experience", "education"}
PREFERRED_SECTIONS = {"preferred", "benefits"}


class SkillExtractor:
    """Extract skills from JD text using taxonomy matching with disambiguation."""

    def __init__(self):
        # Build a reverse lookup: lowercase alias → (canonical_name, category)
        self._alias_map: dict[str, tuple[str, str]] = {}
        for category, skills in SKILL_TAXONOMY.items():
            for canonical, aliases in skills.items():
                # Add the canonical name itself
                self._alias_map[canonical.lower()] = (canonical, category)
                for alias in aliases:
                    self._alias_map[alias.lower()] = (canonical, category)

    def extract(self, text: str, sections: list[DetectedSection] | None = None) -> list[SkillEntry]:
        """Extract skills from text with section-aware required/preferred classification."""
        if not text or not text.strip():
            return []

        found_skills: dict[str, SkillEntry] = {}  # canonical_name → SkillEntry

        if sections:
            # Extract skills per section for required/preferred classification
            for section in sections:
                is_required = section.name in REQUIRED_SECTIONS
                self._extract_from_text(
                    section.content,
                    found_skills,
                    source_section=section.name,
                    required=is_required,
                    full_text=text,
                )
        else:
            # No sections — extract from full text, assume required
            self._extract_from_text(
                text, found_skills, source_section="unknown", required=True, full_text=text
            )

        return list(found_skills.values())

    def _extract_from_text(
        self,
        text: str,
        found_skills: dict[str, SkillEntry],
        source_section: str,
        required: bool,
        full_text: str,
    ) -> None:
        """Extract skills from a text chunk and add to the found_skills dict."""
        # Check each alias in taxonomy
        for alias, (canonical, category) in self._alias_map.items():
            if canonical in found_skills:
                continue  # Already found

            # Word boundary matching to avoid false positives
            # For short aliases (1-2 chars), require very specific context
            if len(alias) <= 2:
                resolved = self._disambiguate(alias, full_text)
                if resolved is None:
                    continue
                canonical = resolved[0]
                category = resolved[1]
                if canonical in found_skills:
                    continue

            # Build word boundary pattern
            # Handle special characters in skill names (C#, C++, .NET)
            escaped = re.escape(alias)
            pattern = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)

            if pattern.search(text):
                found_skills[canonical] = SkillEntry(
                    name=canonical,
                    category=category,
                    required=required,
                    source_section=source_section,
                )

    def _disambiguate(self, alias: str, full_text: str) -> tuple[str, str] | None:
        """Resolve ambiguous short skill names using context keywords."""
        alias_lower = alias.lower()

        if alias_lower not in DISAMBIGUATION:
            return None

        rules = DISAMBIGUATION[alias_lower]
        full_text_lower = full_text.lower()

        # Check context keywords
        context_keywords = rules.get("context_keywords")
        if isinstance(context_keywords, dict):
            for context_kw, resolved_name in context_keywords.items():
                if context_kw in full_text_lower and isinstance(resolved_name, str):
                    # Find the category for the resolved name
                    for category, skills in SKILL_TAXONOMY.items():
                        if resolved_name in skills:
                            return (resolved_name, category)

        # Fall back to default
        default = rules.get("default")
        if isinstance(default, str):
            for category, skills in SKILL_TAXONOMY.items():
                if default in skills:
                    return (default, category)

        return None
