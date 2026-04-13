from src.tasks.contact_form import ContactFormTask
from src.tasks.registration_form import RegistrationFormTask
from src.tasks.dynamic_form import DynamicFormTask

TASK_REGISTRY: dict[str, type] = {
    "contact_form": ContactFormTask,
    "registration_form": RegistrationFormTask,
    "dynamic_form": DynamicFormTask,
}
