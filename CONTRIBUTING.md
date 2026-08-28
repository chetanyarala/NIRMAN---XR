# Contributing to NIRMAN-XR

Thank you for your interest in contributing to NIRMAN-XR! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

Please note that this project is released with a Contributor Code of Conduct. By participating in this project you agree to abide by its terms.

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check the issue list as you might find out that you don't need to create one. When you are creating a bug report, please include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps which reproduce the problem** in as many details as possible
- **Provide specific examples to demonstrate the steps**
- **Describe the behavior you observed after following the steps**
- **Explain which behavior you expected to see instead and why**
- **Include screenshots and animated GIFs if possible**
- **Include your environment details** (OS, Python version, PostgreSQL version, etc.)

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, please include:

- **Use a clear and descriptive title**
- **Provide a step-by-step description of the suggested enhancement**
- **Provide specific examples to demonstrate the steps**
- **Describe the current behavior and the expected behavior**
- **Explain why this enhancement would be useful**

### Pull Requests

- Fill in the required template
- Follow the Python PEP 8 style guide
- Include appropriate test cases
- Update documentation as needed
- Include a clear description of your changes

## Development Setup

### 1. Fork and Clone
```bash
git clone https://github.com/your-username/NIRMAN-XR.git
cd NIRMAN-XR
git remote add upstream https://github.com/chetan-yarala/NIRMAN-XR.git
```

### 2. Create a Feature Branch
```bash
git checkout -b feature/your-feature-name
```

### 3. Setup Development Environment
```bash
bash scripts/setup.sh
```

### 4. Install Development Dependencies
```bash
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 pylint
```

## Coding Standards

### Python Style Guide

- Follow PEP 8 conventions
- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Use descriptive variable and function names

### Code Formatting
```bash
# Format code with Black
black src/ tests/

# Check code style
flake8 src/ tests/

# Run linting
pylint src/
```

### Type Hints
Include type hints in function signatures:

```python
def process_inspection(
    inspection_id: int,
    project_id: int
) -> Dict[str, Any]:
    """Process a construction site inspection."""
    pass
```

### Documentation

- Write docstrings for all public functions and classes
- Use Google-style docstrings:

```python
def calculate_progress(
    observed: float,
    planned: float
) -> float:
    """Calculate construction progress percentage.
    
    Args:
        observed: Observed progress value (0-100)
        planned: Planned progress value (0-100)
    
    Returns:
        Progress variance as percentage
    
    Raises:
        ValueError: If values are out of valid range
    """
    pass
```

## Testing

### Writing Tests
- Create test files in `tests/` directory
- Prefix test files with `test_`
- Use descriptive test function names

### Running Tests
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_module.py -v
```

## Database Schema Changes

If your contribution involves database schema changes:

1. Create a new migration file in `database/schema/`
2. Follow naming convention: `XXX_description.sql` (e.g., `003_add_new_table.sql`)
3. Include both CREATE and DROP statements for rollback
4. Test migrations thoroughly
5. Document the schema changes in the README

Example migration:
```sql
-- Add new column
ALTER TABLE projects ADD COLUMN budget NUMERIC(15,2);

-- Create index
CREATE INDEX idx_projects_budget ON projects(budget);

-- Rollback (in separate file or commented):
-- ALTER TABLE projects DROP COLUMN budget;
-- DROP INDEX idx_projects_budget;
```

## Commit Messages

Write clear and meaningful commit messages:

```
[type] Short description (50 chars max)

Longer explanation if needed. Explain what and why, not how.
Keep paragraphs to 72 characters.

Fixes #issue-number
```

Types:
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `style:` Code style changes
- `refactor:` Code refactoring
- `perf:` Performance improvements
- `test:` Test additions or changes
- `chore:` Build, CI/CD, dependencies

## Areas for Contribution

### High Priority
- [ ] Missing unit tests
- [ ] Database optimization
- [ ] Performance improvements
- [ ] Documentation
- [ ] Bug fixes

### Medium Priority
- [ ] New ML model architectures
- [ ] Additional data ingestion formats
- [ ] API endpoint enhancements
- [ ] Visualization improvements

### Low Priority
- [ ] Code style improvements
- [ ] Refactoring for clarity
- [ ] Example scripts

## ML Model Contributions

If contributing a new ML model:

1. Create new module in `src/ml/`
2. Include proper model architecture documentation
3. Add training script with hyperparameter documentation
4. Include evaluation metrics
5. Save trained model weights
6. Add model tests with sample data

## API Endpoint Contributions

If adding new API endpoints:

1. Add endpoint to `src/api/nirman_api.py`
2. Include request/response models with Pydantic
3. Add comprehensive docstrings
4. Include error handling
5. Write integration tests
6. Update API documentation

## Review Process

1. All pull requests will be reviewed by maintainers
2. Automated tests must pass
3. Code quality checks must pass
4. At least one approval required before merge
5. Ensure your branch is up to date with main

## Questions?

- Open an issue for questions
- Check existing issues for solutions
- Review the documentation
- Check project discussions

## License

By contributing to NIRMAN-XR, you agree that your contributions will be licensed under the same license as the project.

---

Thank you for contributing to NIRMAN-XR!
