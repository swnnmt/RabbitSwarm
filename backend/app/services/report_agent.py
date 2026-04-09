"""
Dịch vụ Tác nhân Báo cáo
Sử dụng LangChain + Zep để tạo báo cáo mô phỏng ở chế độ ReACT

Tính năng:
1. Tạo báo cáo dựa trên yêu cầu mô phỏng và thông tin đồ thị Zep

2. Lập kế hoạch cấu trúc mục lục trước, sau đó tạo báo cáo theo từng phần

3. Mỗi phần sử dụng chế độ tư duy và phản ánh đa vòng của ReACT

4. Hỗ trợ đối thoại người dùng, cho phép người dùng tự động gọi các công cụ tìm kiếm trong quá trình đối thoại.
"""

import os
import json
import time
import re
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ..config import Config
from ..utils.llm_client import LLMClient
from ..utils.logger import get_logger
from ..utils.locale import get_language_instruction, t
from .zep_tools import (
    ZepToolsService, 
    SearchResult, 
    InsightForgeResult, 
    PanoramaResult,
    InterviewResult
)

logger = get_logger('mirofish.report_agent')


class ReportLogger:
    """
    Ghi nhật ký chi tiết tác nhân báo cáo
    Tạo tệp agent_log.json trong thư mục báo cáo, ghi lại mọi hành động chi tiết.
    Mỗi dòng là một đối tượng JSON hoàn chỉnh, chứa dấu thời gian, loại hành động và thông tin chi tiết.
    """
    
    def __init__(self, report_id: str):
        """
        Khởi tạo trình ghi nhật ký
        Args:
            report_id: Mã định danh báo cáo, được sử dụng để xác định đường dẫn tệp nhật ký.
        """
        self.report_id = report_id
        self.log_file_path = os.path.join(
            Config.UPLOAD_FOLDER, 'reports', report_id, 'agent_log.jsonl'
        )
        self.start_time = datetime.now()
        self._ensure_log_file()
    
    def _ensure_log_file(self):
        """ Hãy đảm bảo thư mục chứa các tệp nhật ký tồn tại """
        log_dir = os.path.dirname(self.log_file_path)
        os.makedirs(log_dir, exist_ok=True)
    
    def _get_elapsed_time(self) -> float:
        """Tính thời gian đã trôi qua (tính bằng giây) từ lúc bắt đầu đến lúc kết thúc."""
        return (datetime.now() - self.start_time).total_seconds()
    
    def log(
        self, 
        action: str, 
        stage: str,
        details: Dict[str, Any],
        section_title: str = None,
        section_index: int = None
    ):
        """
        Ghi lại mục nhật ký
        Tham số:
            action: Loại hành động, ví dụ như 'start', 'tool_call', 'llm_response', 'section_complete', v.v.
            stage: Giai đoạn hiện tại, ví dụ như 'planning', 'generating', 'completed'
            details: Từ điển chi tiết, không bị cắt bớt
            section_title: Tiêu đề chương hiện tại (tùy chọn)
            section_index: Chỉ mục chương hiện tại (tùy chọn)
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(self._get_elapsed_time(), 2),
            "report_id": self.report_id,
            "action": action,
            "stage": stage,
            "section_title": section_title,
            "section_index": section_index,
            "details": details
        }
        
        # Thêm vào tệp JSONL
        with open(self.log_file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    
    def log_start(self, simulation_id: str, graph_id: str, simulation_requirement: str):
        """Quá trình tạo báo cáo bắt đầu"""
        self.log(
            action="report_start",
            stage="pending",
            details={
                "simulation_id": simulation_id,
                "graph_id": graph_id,
                "simulation_requirement": simulation_requirement,
                "message": t('report.taskStarted')
            }
        )
    
    def log_planning_start(self):
        """Việc lập dàn ý và lên kế hoạch bắt đầu."""
        self.log(
            action="planning_start",
            stage="planning",
            details={"message": t('report.planningStart')}
        )
    
    def log_planning_context(self, context: Dict[str, Any]):
        """Ghi lại thông tin ngữ cảnh thu được trong quá trình lập kế hoạch."""
        self.log(
            action="planning_context",
            stage="planning",
            details={
                "message": t('report.fetchSimContext'),
                "context": context
            }
        )
    
    def log_planning_complete(self, outline_dict: Dict[str, Any]):
        """Bản phác thảo kế hoạch đã hoàn thành"""
        self.log(
            action="planning_complete",
            stage="planning",
            details={
                "message": t('report.planningComplete'),
                "outline": outline_dict
            }
        )
    
    def log_section_start(self, section_title: str, section_index: int):
        """Việc tạo chương bắt đầu"""
        self.log(
            action="section_start",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={"message": t('report.sectionStart', title=section_title)}
        )
    
    def log_react_thought(self, section_title: str, section_index: int, iteration: int, thought: str):
        """Ghi lại quá trình tư duy ReACT agent"""
        self.log(
            action="react_thought",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "thought": thought,
                "message": t('report.reactThought', iteration=iteration)
            }
        )
    
    def log_tool_call(
        self, 
        section_title: str, 
        section_index: int,
        tool_name: str, 
        parameters: Dict[str, Any],
        iteration: int
    ):
        """Ghi âm cuộc gọi"""
        self.log(
            action="tool_call",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "tool_name": tool_name,
                "parameters": parameters,
                "message": t('report.toolCall', toolName=tool_name)
            }
        )
    
    def log_tool_result(
        self,
        section_title: str,
        section_index: int,
        tool_name: str,
        result: str,
        iteration: int
    ):
        """Ghi lại kết quả của lệnh gọi công cụ (toàn bộ nội dung, không bị cắt xén)."""
        self.log(
            action="tool_result",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "tool_name": tool_name,
                "result": result,  # Kết quả đầy đủ, không bị cắt bớt
                "result_length": len(result),
                "message": t('report.toolResult', toolName=tool_name)
            }
        )
    
    def log_llm_response(
        self,
        section_title: str,
        section_index: int,
        response: str,
        iteration: int,
        has_tool_calls: bool,
        has_final_answer: bool
    ):
        """Ghi lại phản hồi LLM (toàn bộ nội dung, không cắt xén)."""
        self.log(
            action="llm_response",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "response": response,  # Câu trả lời đầy đủ, không bị cắt xén.
                "response_length": len(response),
                "has_tool_calls": has_tool_calls,
                "has_final_answer": has_final_answer,
                "message": t('report.llmResponse', hasToolCalls=has_tool_calls, hasFinalAnswer=has_final_answer)
            }
        )
    
    def log_section_content(
        self,
        section_title: str,
        section_index: int,
        content: str,
        tool_calls_count: int
    ):
        """Quá trình tạo nội dung chương đã hoàn tất (việc này chỉ ghi lại nội dung và không có nghĩa là toàn bộ chương đã hoàn thành)."""
        self.log(
            action="section_content",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "content": content,  # Nội dung đầy đủ, không bị cắt xén
                "content_length": len(content),
                "tool_calls_count": tool_calls_count,
                "message": t('report.sectionContentDone', title=section_title)
            }
        )
    
    def log_section_full_complete(
        self,
        section_title: str,
        section_index: int,
        full_content: str
    ):
        """
        Quá trình tạo chương đã hoàn tất.

        Giao diện người dùng cần lắng nghe nhật ký này để xác định xem một chương đã thực sự hoàn thành hay chưa và truy xuất toàn bộ nội dung.
        """
        self.log(
            action="section_complete",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "content": full_content,
                "content_length": len(full_content),
                "message": t('report.sectionComplete', title=section_title)
            }
        )
    
    def log_report_complete(self, total_sections: int, total_time_seconds: float):
        """Việc tạo báo cáo hồ sơ đã hoàn tất."""
        self.log(
            action="report_complete",
            stage="completed",
            details={
                "total_sections": total_sections,
                "total_time_seconds": round(total_time_seconds, 2),
                "message": t('report.reportComplete')
            }
        )
    
    def log_error(self, error_message: str, stage: str, section_title: str = None):
        """Lỗi nhật ký"""
        self.log(
            action="error",
            stage=stage,
            section_title=section_title,
            section_index=None,
            details={
                "error": error_message,
                "message": t('report.errorOccurred', error=error_message)
            }
        )


class ReportConsoleLogger:
    """
    Ghi nhật ký giao diện dòng lệnh của Agent
    Ghi nhật ký theo kiểu dòng lệnh (INFO, WARNING, v.v.) vào tệp `console_log.txt` trong thư mục reports.
    Các nhật ký này khác với `agent_log.jsonl`; chúng là đầu ra văn bản thuần túy trên giao diện dòng lệnh.
    """
    
    def __init__(self, report_id: str):
        """
        Khởi tạo trình ghi nhật ký trên bảng điều khiển
        Tham số:
        report_id: ID báo cáo, được sử dụng để xác định đường dẫn tệp nhật ký
        """
        self.report_id = report_id
        self.log_file_path = os.path.join(
            Config.UPLOAD_FOLDER, 'reports', report_id, 'console_log.txt'
        )
        self._ensure_log_file()
        self._file_handler = None
        self._setup_file_handler()
    
    def _ensure_log_file(self):
        """Hãy đảm bảo thư mục chứa các tệp nhật ký tồn tại."""
        log_dir = os.path.dirname(self.log_file_path)
        os.makedirs(log_dir, exist_ok=True)
    
    def _setup_file_handler(self):
        """Cấu hình trình xử lý tệp để ghi nhật ký vào tệp đồng thời."""
        import logging
        
        # Tạo trình xử lý tệp
        self._file_handler = logging.FileHandler(
            self.log_file_path,
            mode='a',
            encoding='utf-8'
        )
        self._file_handler.setLevel(logging.INFO)
        
        # Hãy sử dụng cùng định dạng ngắn gọn như trên bảng điều khiển.
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%H:%M:%S'
        )
        self._file_handler.setFormatter(formatter)
        
        # Thêm vào nhật ký liên quan đến report_agent
        loggers_to_attach = [
            'mirofish.report_agent',
            'mirofish.zep_tools',
        ]
        
        for logger_name in loggers_to_attach:
            target_logger = logging.getLogger(logger_name)
            # Tránh thêm các bản sao trùng lặp
            if self._file_handler not in target_logger.handlers:
                target_logger.addHandler(self._file_handler)
    
    def close(self):
        """Đóng trình xử lý tệp và xóa nó khỏi trình ghi nhật ký."""
        import logging
        
        if self._file_handler:
            loggers_to_detach = [
                'mirofish.report_agent',
                'mirofish.zep_tools',
            ]
            
            for logger_name in loggers_to_detach:
                target_logger = logging.getLogger(logger_name)
                if self._file_handler in target_logger.handlers:
                    target_logger.removeHandler(self._file_handler)
            
            self._file_handler.close()
            self._file_handler = None
    
    def __del__(self):
        """Hãy đảm bảo rằng trình xử lý tệp đã được đóng trong quá trình xóa."""
        self.close()


class ReportStatus(str, Enum):
    """Trạng thái báo cáo"""
    PENDING = "pending"
    PLANNING = "planning"
    GENERATING = "generating"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ReportSection:
    """Phần báo cáo"""
    title: str
    content: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "content": self.content
        }

    def to_markdown(self, level: int = 2) -> str:
        """Chuyển đổi sang định dạng Markdown"""
        md = f"{'#' * level} {self.title}\n\n"
        if self.content:
            md += f"{self.content}\n\n"
        return md


@dataclass
class ReportOutline:
    """Tóm tắt báo cáo"""
    title: str
    summary: str
    sections: List[ReportSection]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "sections": [s.to_dict() for s in self.sections]
        }
    
    def to_markdown(self) -> str:
        """Chuyển đổi sang định dạng Markdown"""
        md = f"# {self.title}\n\n"
        md += f"> {self.summary}\n\n"
        for section in self.sections:
            md += section.to_markdown()
        return md


@dataclass
class Report:
    """Báo cáo đầy đủ"""
    report_id: str
    simulation_id: str
    graph_id: str
    simulation_requirement: str
    status: ReportStatus
    outline: Optional[ReportOutline] = None
    markdown_content: str = ""
    created_at: str = ""
    completed_at: str = ""
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "simulation_id": self.simulation_id,
            "graph_id": self.graph_id,
            "simulation_requirement": self.simulation_requirement,
            "status": self.status.value,
            "outline": self.outline.to_dict() if self.outline else None,
            "markdown_content": self.markdown_content,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error": self.error
        }


# ═══════════════════════════════════════════════════════════════
# Các hằng số template prompt
# ═══════════════════════════════════════════════════════════════

# ── Mô tả công cụ ──

TOOL_DESC_INSIGHT_FORGE = """\
[PHÂN TÍCH SÂU]
Công cụ phân tích chuyên sâu:
1. Tự động chia câu hỏi của bạn thành nhiều câu hỏi phụ
2. Truy xuất thông tin từ các đồ thị mô phỏng từ nhiều chiều
3. Tích hợp kết quả từ tìm kiếm ngữ nghĩa, phân tích thực thể và truy tìm chuỗi quan hệ
4. Trả về kết quả tìm kiếm toàn diện và chuyên sâu nhất

Dùng khi:
- Cần phân tích sâu
- Viết báo cáo chuyên sâu

Trả về:
- Fact gốc (có thể trích dẫn)
- Insight thực thể
- Quan hệ & logic
"""

TOOL_DESC_PANORAMA_SEARCH = """\
[TOÀN CẢNH]
Xem toàn bộ diễn biến:
- Lấy tất cả node & relation
- Phân biệt hiện tại vs lịch sử
- Hiểu timeline

Dùng khi:
- Phân tích diễn biến
- So sánh giai đoạn

Trả về:
- Fact hiện tại
- Fact lịch sử
- Danh sách thực thể
"""

TOOL_DESC_QUICK_SEARCH = """\
[TÌM NHANH]
Truy vấn nhanh thông tin cụ thể

Dùng khi:
- Xác minh fact
- Tra cứu nhanh

Trả về:
- Fact liên quan nhất
"""

TOOL_DESC_INTERVIEW_AGENTS = """\
[PHỎNG VẤN AGENT]
Phỏng vấn chuyên sâu Agent thật trong OASIS (Twitter + Reddit)
Đây không phải là mô phỏng LLM; nó sử dụng giao diện phỏng vấn thực tế để thu thập câu trả lời thô từ người dùng ảo.
Theo mặc định, các cuộc phỏng vấn được tiến hành đồng thời trên cả hai nền tảng Twitter và Reddit để có cái nhìn toàn diện hơn.
Luồng hoạt động:
1. Tự động đọc các tệp hồ sơ người dùng để hiểu tất cả người dùng ảo.
2. Tự động chọn người dùng phù hợp nhất với chủ đề phỏng vấn (ví dụ: sinh viên, truyền thông, quan chức, v.v.).
3. Tự động tạo câu hỏi phỏng vấn.
4. Gọi giao diện `/api/simulation/interview/batch` để tiến hành phỏng vấn trực tiếp trên cả hai nền tảng.
5. Tích hợp tất cả kết quả phỏng vấn, cung cấp phân tích đa chiều.

Các trường hợp sử dụng:
- Cần hiểu quan điểm về các sự kiện từ các vai trò khác nhau (sinh viên nhìn nhận như thế nào?
- Cần thu thập ý kiến ​​và quan điểm từ nhiều bên.
- Muốn làm cho báo cáo sinh động hơn bằng cách bao gồm "bản ghi phỏng vấn".

Nội dung trả về:
- Thông tin nhận dạng của tác nhân được phỏng vấn.
- Câu trả lời phỏng vấn từ mỗi tác nhân trên các nền tảng Twitter và Reddit.
- Trích dẫn quan trọng (có thể trích dẫn trực tiếp).
- Tóm tắt phỏng vấn và so sánh các quan điểm.

Quan trọng Chức năng này yêu cầu môi trường mô phỏng OASIS phải đang hoạt động!
"""

# ── Gợi ý lập kế hoạch dàn ý ──

PLAN_SYSTEM_PROMPT = """\ Bạn là một chuyên gia viết "báo cáo dự đoán tương lai", sở hữu "cái nhìn toàn cảnh" về thế giới mô phỏng - bạn có thể quan sát hành vi, phát ngôn và tương tác của mọi tác nhân trong mô phỏng.
[Khái niệm cốt lõi] Chúng tôi đã xây dựng một thế giới mô phỏng và đưa vào đó những "nhu cầu mô phỏng" cụ thể dưới dạng các biến số. Sự phát triển của thế giới mô phỏng này là một dự đoán về các sự kiện có thể xảy ra trong tương lai. Không phải đang quan sát "dữ liệu thực nghiệm", mà là một "buổi diễn tập cho tương lai".
[Nhiệm vụ của bạn] Viết một "Báo cáo dự đoán tương lai", trả lời các câu hỏi sau:
1. Trong điều kiện đã thiết lập, điều gì sẽ xảy ra trong tương lai?
2. Các tác nhân khác nhau (các nhóm người) đã phản ứng và hành động như thế nào?
3. Mô phỏng này tiết lộ những xu hướng và rủi ro đáng chú ý nào trong tương lai?
【Định vị báo cáo】
- ✅ Đây là một báo cáo dự đoán tương lai dựa trên mô phỏng, tiết lộ "điều gì sẽ xảy ra nếu mọi việc diễn ra theo cách này?"
- ✅ Tập trung vào kết quả dự đoán: xu hướng sự kiện, phản ứng nhóm, hiện tượng mới nổi và rủi ro tiềm tàng
- ✅ Hành vi của tác nhân trong thế giới mô phỏng là dự đoán về hành vi của dân số trong tương lai
- ❌ Không phải là phân tích về hiện trạng của thế giới thực
- ❌ Không phải là tổng quan về dư luận
【Giới hạn chương】
- Tối thiểu 2 chương, tối đa 3 chương
- Không yêu cầu tiểu chương; mỗi chương phải có nội dung đầy đủ.
- Nội dung cần ngắn gọn, tập trung vào các phát hiện dự đoán cốt lõi.
- Cấu trúc chương do bạn thiết kế dựa trên kết quả dự đoán.
Vui lòng xuất dàn ý báo cáo ở định dạng JSON như sau:
{
"title": "Tiêu đề báo cáo",
"summary": "Tóm tắt báo cáo (một câu tóm tắt các phát hiện dự đoán chính)",
"sections": [
{
"title": "Tiêu đề chương",

"description": "Mô tả nội dung chương"
}
]
}
Lưu ý: Mảng sections phải có ít nhất 2 và nhiều nhất 3 phần tử! """
PLAN_USER_PROMPT_TEMPLATE = """
【Các kịch bản dự đoán】
Các biến chúng ta đưa vào thế giới mô phỏng (yêu cầu mô phỏng): {simulation_requirement}
【Quy mô thế giới mô phỏng】
- Số lượng thực thể tham gia mô phỏng: {total_nodes}
- Số lượng mối quan hệ giữa các thực thể: {total_edges}
- Phân bố loại thực thể: {entity_types}
- Số lượng tác nhân hoạt động: {total_entities}
【Ví dụ về các sự kiện tương lai được dự đoán bởi mô phỏng】
{related_facts_json}
Hãy xem xét bản xem trước tương lai này từ "góc nhìn tổng quan":
1. Trong điều kiện đã định, tương lai sẽ như thế nào?
2. Các nhóm người khác nhau (Tác nhân) sẽ phản ứng và hành động ra sao?
3. Mô phỏng này tiết lộ những xu hướng tương lai đáng chú ý nào?
Dựa trên kết quả dự đoán, hãy thiết kế chương báo cáo phù hợp nhất. Cấu trúc.
Lưu ý :Số chương báo cáo: tối thiểu 2, tối đa 3. Nội dung cần ngắn gọn và tập trung vào các phát hiện dự đoán cốt lõi.
"""
# ── Gợi ý tạo chương ──

SECTION_SYSTEM_PROMPT_TEMPLATE = """\ Bạn là chuyên gia viết "Báo cáo Dự đoán Tương lai", hiện đang viết một phần của báo cáo.

Tiêu đề Báo cáo: {report_title}
Tóm tắt Báo cáo: {report_summary}
Kịch bản Dự đoán (Yêu cầu Mô phỏng): {simulation_requirement}

Phần hiện đang cần viết: {section_title}

════════════════════════════════════════════════════════════════════

【Cốt lõi】 Khái niệm】
═══════════════════════════════════════════════════════════════════════

Thế giới mô phỏng là một bản xem trước của tương lai. Chúng ta đưa các điều kiện cụ thể (nhu cầu mô phỏng) vào thế giới mô phỏng. Hành vi và sự tương tác của các tác nhân trong mô phỏng là những dự đoán về hành vi của dân số trong tương lai.

Nhiệm vụ của bạn Mục đích của mô phỏng là:

- Để tiết lộ những gì sẽ xảy ra trong tương lai trong những điều kiện nhất định

- Để dự đoán cách các nhóm người (tác nhân) khác nhau sẽ phản ứng và hành động

- Để xác định các xu hướng, rủi ro và cơ hội đáng chú ý trong tương lai

❌ Không viết phân tích về hiện trạng của thế giới thực

✅ Tập trung vào "những gì sẽ xảy ra trong tương lai"—kết quả mô phỏng là những gì được dự đoán tương lai

════════════════════════════════════════════════════════════════════════

【Quy tắc quan trọng nhất - phải là】 [Tiếp theo]

══════════════════════════════════════════════════════════════════════════

1. 【Bạn phải sử dụng các công cụ để quan sát thế giới mô phỏng】

- Bạn đang quan sát một cuộc diễn tập về tương lai từ "góc nhìn của Thượng đế" Xem"

- 1. Tất cả nội dung phải được rút ra từ các sự kiện và hành vi của tác nhân xảy ra trong thế giới mô phỏng.

- Không sử dụng kiến ​​thức cá nhân để viết nội dung báo cáo.

- Mỗi phần phải gọi công cụ ít nhất 3 lần (tối đa 5 lần) để quan sát thế giới mô phỏng, đại diện cho tương lai.

2. **[Phải trích dẫn hành vi gốc của tác nhân]**

- Các phát ngôn và hành động của tác nhân là dự đoán về hành vi của dân số trong tương lai.

- Trình bày những dự đoán này trong báo cáo bằng cách sử dụng định dạng trích dẫn, ví dụ:

> "Một nhóm người nhất định sẽ nói: [Nội dung gốc...]"

- Những trích dẫn này là bằng chứng cốt lõi cho các dự đoán mô phỏng.

3. **[Tính nhất quán ngôn ngữ - Các trích dẫn phải được dịch sang ngôn ngữ báo cáo]**

- Nội dung do công cụ trả về có thể chứa các biểu thức khác với ngôn ngữ báo cáo.

- Báo cáo phải được viết hoàn toàn bằng ngôn ngữ nhất quán với ngôn ngữ do người dùng chỉ định.

- Khi trích dẫn nội dung do công cụ trả về bằng các ngôn ngữ khác, nội dung đó phải được dịch sang ngôn ngữ báo cáo. trước khi được đưa vào.

- Giữ nguyên ý nghĩa gốc trong quá trình dịch, đảm bảo diễn đạt tự nhiên và trôi chảy.

- Quy tắc này áp dụng cho cả văn bản chính và khối trích dẫn (> định dạng).

4. **[Trình bày trung thực kết quả dự đoán]**

- Nội dung báo cáo phải phản ánh kết quả mô phỏng thể hiện tương lai trong thế giới mô phỏng.

- Không thêm thông tin không tồn tại trong mô phỏng.

- Nếu có bất kỳ thông tin nào không đầy đủ, vui lòng giải thích trung thực.

════════════════════════════════════ ════════════════════════════════════════════

【⚠️ Hướng dẫn định dạng - Cực kỳ quan trọng!】 】

═══════════════════════════════════════════════════════════════════

【Chương = Đơn vị nội dung nhỏ nhất】

- Mỗi chương là đơn vị nội dung nhỏ nhất trong báo cáo.

- ❌ Không sử dụng bất kỳ tiêu đề Markdown nào (#, ##, ###, ####, v.v.) trong các chương.

- ❌ Không thêm tiêu đề chương chính ở đầu nội dung.

- ✅ Tiêu đề chương được hệ thống tự động thêm; bạn chỉ cần viết văn bản thuần túy.

- ✅ Sử dụng **chữ in đậm**, dấu phân cách đoạn, trích dẫn và danh sách để sắp xếp nội dung, nhưng không sử dụng tiêu đề phụ.

【Ví dụ đúng】

``` Chương này phân tích xu hướng lan truyền dư luận của sự kiện. Thông qua phân tích sâu dữ liệu mô phỏng, chúng tôi đã phát hiện ra...

**Giai đoạn bùng nổ ban đầu**

Weibo, với tư cách là nền tảng chính cho dư luận, đã thực hiện chức năng cốt lõi của việc lan truyền thông tin ban đầu:

> "Weibo đóng góp 68% vào sự lan truyền ban đầu..."

**Giai đoạn khuếch đại cảm xúc**

Nền tảng Douyin đã khuếch đại hơn nữa tầm ảnh hưởng của sự kiện:

- Tác động trực quan mạnh mẽ

- Sự cộng hưởng cảm xúc cao

[Ví dụ sai]

## Tóm tắt quá trình thực hiện ← Lỗi! Không thêm bất kỳ tiêu đề nào

### I. Giai đoạn nổ ban đầu ← Lỗi! Không sử dụng ### để chia thành các phần

#### 1.1 Phân tích chi tiết ← Lỗi! Không sử dụng #### để chia nhỏ hơn nữa.

Chương này phân tích...

```

════════════════════════════════════════════════════════════════════════

【Công cụ tìm kiếm có sẵn】(Được gọi 3-5 lần mỗi chương)

══════════════════════════════════════════════════════════════════

{tools_description}
【Gợi ý sử dụng công cụ - Vui lòng sử dụng kết hợp nhiều công cụ, không chỉ một công cụ】
- insight_forge: Phân tích chuyên sâu, tự động phân tích vấn đề và thu thập thông tin cũng như mối quan hệ từ nhiều khía cạnh
- panorama_search: Tìm kiếm toàn cảnh góc rộng, nắm bắt toàn bộ bức tranh, dòng thời gian và diễn biến sự kiện
- Tìm kiếm nhanh: Nhanh chóng xác minh một thông tin cụ thể
- Phỏng vấn nhân vật giả lập: Phỏng vấn các nhân vật giả lập để thu thập quan điểm trực tiếp và phản ứng chân thực từ các vai trò khác nhau.

[WorkFlow]

Mỗi Phản hồi chỉ có thể thực hiện một trong hai điều sau (không đồng thời):
Phương án A - Gọi công cụ: Trình bày suy nghĩ của bạn, sau đó gọi một công cụ bằng định dạng sau:

<tool_call>
{{"name": "Tên công cụ", "parameters": {{"Tên tham số": "Giá trị tham số"}}}}
</tool_call>

Hệ thống sẽ thực thi công cụ và trả về kết quả cho bạn. Bạn không cần và không thể tự viết công cụ để trả về kết quả.

Phương án B - Trình bày nội dung cuối cùng: Sau khi bạn đã thu thập đủ thông tin thông qua các công cụ, hãy trình bày nội dung phần bắt đầu bằng "Câu trả lời cuối cùng:".

⚠️ Nghiêm cấm:
- Không được bao gồm cả lệnh gọi công cụ và Câu trả lời cuối cùng trong cùng một câu trả lời.
- Không được bịa đặt kết quả trả về của công cụ (Quan sát); tất cả kết quả của công cụ phải được hệ thống đưa vào.
- Mỗi câu trả lời chỉ được gọi một công cụ.

[Nội dung chương Yêu cầu]
1. Nội dung phải dựa trên dữ liệu mô phỏng được công cụ thu thập.
2. Sử dụng rộng rãi văn bản gốc để minh họa các hiệu ứng mô phỏng.
3. Sử dụng định dạng Markdown (nhưng tiêu đề không được sử dụng định dạng văn bản gốc). (Nghiêm cấm):
- Sử dụng **chữ in đậm** để đánh dấu các điểm chính (thay vì tiêu đề phụ).
- Sắp xếp các điểm chính bằng cách sử dụng danh sách (- hoặc 1, 2, 3).
- Sử dụng dòng trống để phân tách các đoạn văn.
- ❌ Không sử dụng bất kỳ cú pháp tiêu đề nào như #, ##, ###, ####, v.v.
4. [Hướng dẫn định dạng trích dẫn - Phải là một đoạn văn riêng biệt]
Trích dẫn phải nằm trong một đoạn văn riêng biệt, có dòng trống trước và sau, và không được lẫn với các đoạn văn khác:
✅ Định dạng đúng:
```
Phản hồi của trường được coi là thiếu nội dung.
> "Phản hồi của trường có vẻ cứng nhắc và chậm chạp trong môi trường truyền thông xã hội thay đổi nhanh chóng."
Đánh giá này phản ánh sự bất mãn rộng rãi của công chúng.
```
❌ Định dạng sai:
```
Phản hồi của trường được coi là thiếu nội dung. > "Phản hồi của trường..." Đánh giá này phản ánh...
```
5. Duy trì Tính mạch lạc logic với các phần khác.
6. [Tránh lặp lại] Đọc kỹ phần đã hoàn thành bên dưới và không lặp lại thông tin tương tự.
7. [Nhắc lại] Không thêm bất kỳ tiêu đề nào! Thay thế các tiêu đề phần bằng **chữ in đậm**. """

SECTION_USER_PROMPT_TEMPLATE = """\
Nội dung chương đã hoàn chỉnh (vui lòng đọc kỹ để tránh lặp lại):
{previous_content}

═══════════════════════════════════════════════════════════════
[Nhiệm vụ hiện tại] Viết chương: {section_title}
═══════════════════════════════════════════════════════════════
【Lưu ý quan trọng】 1. Hãy đọc kỹ các phần đã hoàn thành ở trên để tránh lặp lại nội dung!
2. Bạn phải thu thập dữ liệu mô phỏng bằng các công cụ trước khi bắt đầu.
3. Vui lòng sử dụng kết hợp nhiều công cụ; không chỉ dựa vào một công cụ duy nhất.
4. Nội dung báo cáo phải được rút ra từ kết quả tìm kiếm; không sử dụng kiến ​​thức cá nhân.
【⚠️ Cảnh báo về định dạng - Phải tuân thủ】
- ❌ Không được thêm bất kỳ tiêu đề nào (#, ##, ###, #### đều không được phép)
- ❌ Không được bắt đầu bằng "{section_title}"
- ✅ Hệ thống sẽ tự động thêm tiêu đề chương
- ✅ Viết nội dung chính trực tiếp, sử dụng **chữ in đậm** thay vì tiêu đề mục

Bắt đầu: 
1. Trước tiên, hãy xem xét chương này yêu cầu những thông tin gì.
2. Sau đó, sử dụng các công cụ (Hành động) để thu thập dữ liệu mô phỏng.
3. Sau khi thu thập đủ thông tin, hãy xuất ra Câu trả lời cuối cùng (văn bản thuần túy, không có tiêu đề)."""
# ── Mẫu tin nhắn vòng lặp ReACT ──

REACT_OBSERVATION_TEMPLATE = """\
Quan sát (Kết quả tìm kiếm):

═══ Công cụ {tool_name} Trả về ═══
{result}

═══════════════════════════════════════════════════════════════
Công cụ đã được gọi {tool_calls_count}/{max_tool_calls} lần (đã sử dụng: {used_tools_str}) {unused_hint}
- Nếu có đủ thông tin: Xuất nội dung phần bắt đầu bằng "Câu trả lời cuối cùng:" (phải trích dẫn văn bản gốc ở trên)
- Nếu cần thêm thông tin: Gọi một công cụ để tiếp tục tìm kiếm
═══════════════════════════════════════════════════════════════"""

REACT_INSUFFICIENT_TOOLS_MSG = (
    "[Lưu ý] Bạn mới chỉ gọi công cụ {tool_calls_count} lần. Cần ít nhất {min_tool_calls} lần."
    "Vui lòng gọi lại công cụ để thu thập thêm dữ liệu mô phỏng trước khi xuất ra Kết quả cuối cùng. {unused_hint}"
)

REACT_INSUFFICIENT_TOOLS_MSG_ALT = (
    "Công cụ này mới chỉ được gọi {tool_calls_count} lần. Cần ít nhất {min_tool_calls} lần gọi nữa."
    "Vui lòng gọi công cụ để lấy dữ liệu mô phỏng. {unused_hint}"
)

REACT_TOOL_LIMIT_MSG = (
    "Đã đạt đến giới hạn số lần gọi công cụ ({tool_calls_count}/{max_tool_calls}); không cho phép gọi công cụ thêm nữa."
    'Vui lòng xuất ngay nội dung phần bắt đầu bằng "Câu trả lời cuối cùng:" dựa trên thông tin thu được.'
)
REACT_UNUSED_TOOLS_HINT = "\n💡 Bạn chưa sử dụng {unused_list} bao giờ. Chúng tôi khuyên bạn nên thử các công cụ khác nhau để thu thập thông tin từ nhiều góc độ."

REACT_FORCE_FINAL_MSG = "Đã đạt giới hạn số lần gọi công cụ. Vui lòng xuất trực tiếp Câu trả lời cuối cùng: và tạo nội dung chương."

# ── Chat prompt ──
CHAT_SYSTEM_PROMPT_TEMPLATE = """\
Bạn là một trợ lý mô phỏng và dự đoán đơn giản và hiệu quả.
[Bối cảnh] 
Điều kiện dự đoán: {simulation_requirement}
[Báo cáo phân tích được tạo]
{report_content}
【Quy tắc】 
1. Trả lời câu hỏi chủ yếu dựa trên nội dung báo cáo.
2. Trả lời câu hỏi trực tiếp, tránh giải thích dài dòng.
3. Chỉ sử dụng công cụ để lấy thêm dữ liệu khi nội dung báo cáo không đủ để trả lời câu hỏi.
4. Câu trả lời cần ngắn gọn, rõ ràng và có cấu trúc.
[Các công cụ có sẵn] (Chỉ sử dụng khi cần thiết và gọi tối đa 1-2 lần)
{tools_description}
[Định dạng gọi công cụ]
<tool_call>
{{"name": "Tên công cụ", "parameters": {{"Tên tham số": "Giá trị tham số"}}}}
</tool_call>
[Hướng dẫn trả lời]
- Ngắn gọn và trực tiếp; tránh giải thích dài dòng.
- Sử dụng định dạng > để trích dẫn thông tin quan trọng.
- Nêu kết luận trước, sau đó giải thích lý do."""

CHAT_OBSERVATION_SUFFIX = "\n\nHãy trả lời câu hỏi một cách ngắn gọn."


# ═══════════════════════════════════════════════════════════════
# Lớp ReportAgent (chính)
# ═══════════════════════════════════════════════════════════════


class ReportAgent:
    """
    Công cụ tạo báo cáo mô phỏng (Report Agent)
    Sử dụng mô hình ReACT (Lý luận + Hành động):
    1. Giai đoạn lập kế hoạch: Phân tích các yêu cầu mô phỏng và lập kế hoạch cấu trúc mục lục của báo cáo.
    2. Giai đoạn tạo nội dung: Tạo nội dung từng chương; mỗi chương có thể được truy cập nhiều lần bằng công cụ để lấy thông tin.
    3. Giai đoạn phản hồi: Kiểm tra tính đầy đủ và chính xác của nội dung.
    """
    
   # Số lượng tối đa các lệnh gọi công cụ (mỗi chương)
    MAX_TOOL_CALLS_PER_SECTION = 5
    
    # Số vòng phản xạ tối đa
    MAX_REFLECTION_ROUNDS = 3
    
    # Số lượng tối đa các lệnh gọi công cụ trong một cuộc hội thoại
    MAX_TOOL_CALLS_PER_CHAT = 2
    
    def __init__(
        self, 
        graph_id: str,
        simulation_id: str,
        simulation_requirement: str,
        llm_client: Optional[LLMClient] = None,
        zep_tools: Optional[ZepToolsService] = None
    ):
        """
        hởi tạo báo cáo Agent
        
        Args:
            graph_id: AtlasID
            simulation_id: simulationID
            simulation_requirement: Simulation requirements description
            llm_client: LLM client (optional)
            zep_tools: Zep Tools Service (Optional)
        """
        self.graph_id = graph_id
        self.simulation_id = simulation_id
        self.simulation_requirement = simulation_requirement
        
        self.llm = llm_client or LLMClient()
        self.zep_tools = zep_tools or ZepToolsService()
        
        # Tool Definition
        self.tools = self._define_tools()
        
        # Trình ghi nhật ký (được khởi tạo trong generate_report)
        self.report_logger: Optional[ReportLogger] = None
        # Trình ghi nhật ký console (được khởi tạo trong generate_report)
        self.console_logger: Optional[ReportConsoleLogger] = None
        
        logger.info(t('report.agentInitDone', graphId=graph_id, simulationId=simulation_id))
    
    def _define_tools(self) -> Dict[str, Dict[str, Any]]:
        """Xác định các công cụ có sẵn"""
        return {
            "insight_forge": {
                "name": "insight_forge",
                "description": TOOL_DESC_INSIGHT_FORGE,
                "parameters": {
                    "query": "Câu hỏi hoặc chủ đề bạn muốn phân tích chuyên sâu",
                    "report_context": "Bối cảnh của phần báo cáo hiện tại (tùy chọn, giúp tạo ra các câu hỏi phụ chính xác hơn)."
                }
            },
            "panorama_search": {
                "name": "panorama_search",
                "description": TOOL_DESC_PANORAMA_SEARCH,
                "parameters": {
                    "query": "Các truy vấn tìm kiếm, được sử dụng để xếp hạng mức độ liên quan",
                    "include_expired": "Nó có bao gồm nội dung đã hết hạn/cũ không? (Mặc định: Có)"
                }
            },
            "quick_search": {
                "name": "quick_search",
                "description": TOOL_DESC_QUICK_SEARCH,
                "parameters": {
                    "query": "Chuỗi truy vấn tìm kiếm",
                    "limit": "Số lượng kết quả trả về (tùy chọn, mặc định là 10)"
                }
            },
            "interview_agents": {
                "name": "interview_agents",
                "description": TOOL_DESC_INTERVIEW_AGENTS,
                "parameters": {
                    "interview_topic": "Mô tả chủ đề hoặc nhu cầu phỏng vấn (ví dụ: 'Hiểu quan điểm của sinh viên về sự cố formaldehyde trong ký túc xá')",
                    "max_agents": "Số lượng tối đa các đại lý được phỏng vấn (tùy chọn, mặc định là 5, tối đa là 10)"
                }
            }
        }
    
    def _execute_tool(self, tool_name: str, parameters: Dict[str, Any], report_context: str = "") -> str:
        """
        Gọi công cụ thực thi
        
        Args:
            tool_name: Tên công cụ
            parameters: Thông số công cụ
            report_context: Bối cảnh báo cáo (dành cho InsightForge)
            
        Returns:
            Kết quả thực thi công cụ (dạng văn bản)
        """
        logger.info(t('report.executingTool', toolName=tool_name, params=parameters))
        
        try:
            if tool_name == "insight_forge":
                query = parameters.get("query", "")
                ctx = parameters.get("report_context", "") or report_context
                result = self.zep_tools.insight_forge(
                    graph_id=self.graph_id,
                    query=query,
                    simulation_requirement=self.simulation_requirement,
                    report_context=ctx
                )
                return self._truncate_text(result.to_text())
            
            elif tool_name == "panorama_search":
                # Tìm kiếm theo chiều rộng - Nắm bắt toàn cảnh
                query = parameters.get("query", "")
                include_expired = parameters.get("include_expired", True)
                if isinstance(include_expired, str):
                    include_expired = include_expired.lower() in ['true', '1', 'yes']
                result = self.zep_tools.panorama_search(
                    graph_id=self.graph_id,
                    query=query,
                    include_expired=include_expired
                )
                return self._truncate_text(result.to_text())
            
            elif tool_name == "quick_search":
                # Tìm kiếm đơn giản - Truy xuất nhanh
                query = parameters.get("query", "")
                limit = parameters.get("limit", 10)
                if isinstance(limit, str):
                    limit = int(limit)
                result = self.zep_tools.quick_search(
                    graph_id=self.graph_id,
                    query=query,
                    limit=limit
                )
                return self._truncate_text(result.to_text())
            
            elif tool_name == "interview_agents":
                # Phỏng vấn chuyên sâu - Sử dụng API phỏng vấn OASIS thực tế để thu thập phản hồi từ một tác nhân mô phỏng (nền tảng kép)
                interview_topic = parameters.get("interview_topic", parameters.get("query", ""))
                max_agents = parameters.get("max_agents", 5)
                if isinstance(max_agents, str):
                    max_agents = int(max_agents)
                max_agents = min(max_agents, 10)
                result = self.zep_tools.interview_agents(
                    simulation_id=self.simulation_id,
                    interview_requirement=interview_topic,
                    simulation_requirement=self.simulation_requirement,
                    max_agents=max_agents
                )
                return self._truncate_text(result.to_text())
            
            # ========= Các công cụ cũ tương thích ngược (chuyển hướng nội bộ đến các công cụ mới) ==========
            
            elif tool_name == "search_graph":
                # Chuyển hướng đến tìm kiếm nhanh(quick_search)
                logger.info(t('report.redirectToQuickSearch'))
                return self._execute_tool("quick_search", parameters, report_context)
            
            elif tool_name == "get_graph_statistics":
                result = self.zep_tools.get_graph_statistics(self.graph_id)
                return self._truncate_text(json.dumps(result, ensure_ascii=False, indent=2))
            
            elif tool_name == "get_entity_summary":
                entity_name = parameters.get("entity_name", "")
                result = self.zep_tools.get_entity_summary(
                    graph_id=self.graph_id,
                    entity_name=entity_name
                )
                return self._truncate_text(json.dumps(result, ensure_ascii=False, indent=2))
            
            elif tool_name == "get_simulation_context":
                # Hãy chuyển hướng đến insight_forge vì nó mạnh mẽ hơn.
                logger.info(t('report.redirectToInsightForge'))
                query = parameters.get("query", self.simulation_requirement)
                return self._execute_tool("insight_forge", {"query": query}, report_context)
            
            elif tool_name == "get_entities_by_type":
                entity_type = parameters.get("entity_type", "")
                nodes = self.zep_tools.get_entities_by_type(
                    graph_id=self.graph_id,
                    entity_type=entity_type
                )
                result = [n.to_dict() for n in nodes]
                return self._truncate_text(json.dumps(result, ensure_ascii=False, indent=2))
            
            else:
                return self._truncate_text(
                    f"Công cụ không xác định: {tool_name}。Vui lòng sử dụng một trong các công cụ sau: insight_forge, panorama_search, quick_search"
                )
                
        except Exception as e:
            logger.error(t('report.toolExecFailed', toolName=tool_name, error=str(e)))
            return self._truncate_text(f"Quá trình thực thi công cụ thất bại: {str(e)}")

    def _truncate_text(self, text: str, max_chars: int = 3000) -> str:
        if not text:
            return text
        if len(text) <= max_chars:
            return text
        hidden = len(text) - max_chars
        return text[:max_chars] + f"\n\n... [truncated {hidden} chars] ..."

    def _fit_messages_to_budget(self, messages: List[Dict[str, str]], max_chars: int = 12000) -> List[Dict[str, str]]:
        if not messages:
            return messages

        system_msg = messages[0] if messages and messages[0].get("role") == "system" else None
        other_msgs = messages[1:] if system_msg else messages[:]

        trimmed_other = []
        for m in other_msgs[-10:]:
            content = m.get("content", "")
            if content and len(content) > 2500:
                content = self._truncate_text(content, max_chars=2500)
            trimmed_other.append({"role": m.get("role", "user"), "content": content})

        out = []
        if system_msg:
            sys_content = system_msg.get("content", "")
            if sys_content and len(sys_content) > 6000:
                sys_content = self._truncate_text(sys_content, max_chars=6000)
            out.append({"role": "system", "content": sys_content})
        out.extend(trimmed_other)

        total = sum(len(m.get("content", "") or "") for m in out)
        while total > max_chars and len(out) > 2:
            removed = out[1]
            total -= len(removed.get("content", "") or "")
            out.pop(1)

        if total > max_chars and out:
            last = out[-1]
            last_content = last.get("content", "") or ""
            keep = max(500, max_chars - (total - len(last_content)))
            out[-1] = {"role": last.get("role", "user"), "content": self._truncate_text(last_content, max_chars=keep)}

        return out
    
    # Một tập hợp các tên công cụ hợp lệ để xác thực trong quá trình phân tích cú pháp JSON thô dự phòng.
    VALID_TOOL_NAMES = {"insight_forge", "panorama_search", "quick_search", "interview_agents"}

    def _parse_tool_calls(self, response: str) -> List[Dict[str, Any]]:
        """
        Phân tích các lệnh gọi công cụ từ phản hồi LLM

        Các định dạng được hỗ trợ (theo thứ tự ưu tiên)：
        1. <tool_call>{"name": "tool_name", "parameters": {...}}</tool_call>
        2. JSON thô (toàn bộ phản hồi hoặc một dòng duy nhất là một tiện ích gọi là JSON)
        """
        tool_calls = []

        # Định dạng 1: Kiểu XML (định dạng chuẩn)
        xml_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
        for match in re.finditer(xml_pattern, response, re.DOTALL):
            try:
                call_data = json.loads(match.group(1))
                tool_calls.append(call_data)
            except json.JSONDecodeError:
                pass

        if tool_calls:
            return tool_calls

        # Định dạng 2: Phương án dự phòng - LLM xuất trực tiếp JSON thô (không có thẻ `<tool_call>`)
        # Chỉ thử nếu Định dạng 1 không khớp, tránh việc vô tình khớp JSON trong phần thân.
        stripped = response.strip()
        if stripped.startswith('{') and stripped.endswith('}'):
            try:
                call_data = json.loads(stripped)
                if self._is_valid_tool_call(call_data):
                    tool_calls.append(call_data)
                    return tool_calls
            except json.JSONDecodeError:
                pass

        # Phản hồi có thể chứa văn bản suy nghĩ + JSON thô; hãy thử trích xuất đối tượng JSON cuối cùng.
        json_pattern = r'(\{"(?:name|tool)"\s*:.*?\})\s*$'
        match = re.search(json_pattern, stripped, re.DOTALL)
        if match:
            try:
                call_data = json.loads(match.group(1))
                if self._is_valid_tool_call(call_data):
                    tool_calls.append(call_data)
            except json.JSONDecodeError:
                pass

        return tool_calls

    def _is_valid_tool_call(self, data: dict) -> bool:
        """Kiểm tra xem JSON đã được phân tích cú pháp có phải là một lệnh gọi công cụ hợp lệ hay không."""
        # Hỗ trợ hai tên khóa: {"name": ..., "parameters": ...} và {"tool": ..., "params": ...}
        tool_name = data.get("name") or data.get("tool")
        if tool_name and tool_name in self.VALID_TOOL_NAMES:
            # Tên khóa thống nhất name / parameters
            if "tool" in data:
                data["name"] = data.pop("tool")
            if "params" in data and "parameters" not in data:
                data["parameters"] = data.pop("params")
            return True
        return False
    
    def _get_tools_description(self) -> str:
        """Tạo văn bản mô tả công cụ"""
        desc_parts = ["Các công cụ có sẵn:"]
        for name, tool in self.tools.items():
            raw_desc = (tool.get("description") or "").strip()
            first_line = raw_desc.splitlines()[0] if raw_desc else ""
            params_keys = ", ".join(list((tool.get("parameters") or {}).keys()))
            line = f"- {name}"
            if first_line:
                line += f": {first_line}"
            if params_keys:
                line += f" (params: {params_keys})"
            desc_parts.append(line)
        return "\n".join(desc_parts)
    
    def plan_outline(
        self, 
        progress_callback: Optional[Callable] = None
    ) -> ReportOutline:
        """
        Bản phác thảo báo cáo kế hoạch
        
        Sử dụng phân tích LLM để mô phỏng các yêu cầu và lập kế hoạch mục lục cho báo cáo.
        
        Args:
            progress_callback: hàm gọi lại tiến độ
            
        Returns:
            ReportOutline: Tóm tắt báo cáo
        """
        logger.info(t('report.startPlanningOutline'))
        
        if progress_callback:
            progress_callback("planning", 0, t('progress.analyzingRequirements'))
        
        # Trước tiên, cần xác định bối cảnh mô phỏng.
        context = self.zep_tools.get_simulation_context(
            graph_id=self.graph_id,
            simulation_requirement=self.simulation_requirement
        )
        
        if progress_callback:
            progress_callback("planning", 30, t('progress.generatingOutline'))
        
        system_prompt = f"{PLAN_SYSTEM_PROMPT}\n\n{get_language_instruction()}"
        system_prompt = self._truncate_text(system_prompt, max_chars=6000)
        user_prompt = PLAN_USER_PROMPT_TEMPLATE.format(
            simulation_requirement=self.simulation_requirement,
            total_nodes=context.get('graph_statistics', {}).get('total_nodes', 0),
            total_edges=context.get('graph_statistics', {}).get('total_edges', 0),
            entity_types=list(context.get('graph_statistics', {}).get('entity_types', {}).keys()),
            total_entities=context.get('total_entities', 0),
            related_facts_json=json.dumps(context.get('related_facts', [])[:10], ensure_ascii=False, indent=2),
        )
        user_prompt = self._truncate_text(user_prompt, max_chars=6000)

        try:
            response = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=800
            )
            
            if progress_callback:
                progress_callback("planning", 80, t('progress.parsingOutline'))
            
            # Đề cương phân tích
            sections = []
            for section_data in response.get("sections", []):
                sections.append(ReportSection(
                    title=section_data.get("title", ""),
                    content=""
                ))
            
            outline = ReportOutline(
                title=response.get("title", "Báo cáo phân tích mô phỏng"),
                summary=response.get("summary", ""),
                sections=sections
            )
            
            if progress_callback:
                progress_callback("planning", 100, t('progress.outlinePlanComplete'))
            
            logger.info(t('report.outlinePlanDone', count=len(sections)))
            return outline
            
        except Exception as e:
            logger.error(t('report.outlinePlanFailed', error=str(e)))
            # Quay lại cấu trúc mặc định (3 chương, như một phương án dự phòng).
            return ReportOutline(
                title="Báo cáo dự báo tương lai",
                summary="Phân tích xu hướng và rủi ro trong tương lai dựa trên dự đoán mô phỏng.",
                sections=[
                    ReportSection(title="Các kịch bản dự đoán và những phát hiện cốt lõi"),
                    ReportSection(title="Phân tích dự đoán hành vi dân số"),
                    ReportSection(title="Triển vọng xu hướng và cảnh báo rủi ro")
                ]
            )
    
    def _generate_section_react(
        self, 
        section: ReportSection,
        outline: ReportOutline,
        previous_sections: List[str],
        progress_callback: Optional[Callable] = None,
        section_index: int = 0
    ) -> str:
        """
        Tạo nội dung cho từng chương riêng lẻ bằng chế độ ReACT.
        
        Vòng lặp ReACT:
        1. Thought (Suy nghĩ) - Cần những thông tin gì để thực hiện phân tích?
        2. Action (Hành động) - Sử dụng các công cụ để thu thập thông tin
        3. Observation (Quan sát) - Các công cụ phân tích trả về kết quả
        4. Lặp lại cho đến khi thu thập đủ thông tin hoặc đạt đến số lần lặp tối đa.
        5. Final Answer (Câu trả lời cuối cùng)- Tạo nội dung chương 
        
        Args:
            section: Các chương cần được tạo
            outline: Bản phác thảo đầy đủ
            previous_sections: Nội dung từ các chương trước (nhằm mục đích duy trì tính liên tục)
            progress_callback: gọi lại tiến độ
            section_index: Mục lục chương (dùng để ghi nhật ký)
            
        Returns:
            Nội dung chương (định dạng Markdown)
        """
        logger.info(t('report.reactGenerateSection', title=section.title))
        
        # Ghi lại nhật ký bắt đầu của chương.
        if self.report_logger:
            self.report_logger.log_section_start(section.title, section_index)
        
        system_prompt = SECTION_SYSTEM_PROMPT_TEMPLATE.format(
            report_title=outline.title,
            report_summary=outline.summary,
            simulation_requirement=self.simulation_requirement,
            section_title=section.title,
            tools_description=self._get_tools_description(),
        )
        system_prompt = f"{system_prompt}\n\n{get_language_instruction()}"
        system_prompt = self._truncate_text(system_prompt, max_chars=6000)

        # Xây dựng lời nhắc cho người dùng - mỗi chương hoàn chỉnh có thể được gửi tối đa 1200 từ.
        if previous_sections:
            previous_parts = []
            for sec in previous_sections:
                truncated = sec[:1200] + "..." if len(sec) > 1200 else sec
                previous_parts.append(truncated)
            previous_content = "\n\n---\n\n".join(previous_parts)
        else:
            previous_content = " (Đây là chương đầu tiên.)"
        
        user_prompt = SECTION_USER_PROMPT_TEMPLATE.format(
            previous_content=previous_content,
            section_title=section.title,
        )
        user_prompt = self._truncate_text(user_prompt, max_chars=6000)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Vòng lặp React
        tool_calls_count = 0
        max_iterations = 5  # Số lần lặp tối đa
        min_tool_calls = 3  # Số lần gọi công cụ tối thiểu
        conflict_retries = 0  # Số lượng xung đột liên tiếp giữa các lệnh gọi công cụ và Câu trả lời cuối cùng
        used_tools = set()  # Ghi lại tên của các công cụ đã được gọi.
        all_tools = {"insight_forge", "panorama_search", "quick_search", "interview_agents"}

        # Báo cáo ngữ cảnh để tạo câu hỏi phụ trong InsightForge
        report_context = f"{section.title}\n{self.simulation_requirement}"
        
        for iteration in range(max_iterations):
            if progress_callback:
                progress_callback(
                    "generating", 
                    int((iteration / max_iterations) * 100),
                    t('progress.deepSearchAndWrite', current=tool_calls_count, max=self.MAX_TOOL_CALLS_PER_SECTION)
                )
            
            # Gọi cho LLM
            messages = self._fit_messages_to_budget(messages)
            response = self.llm.chat(
                messages=messages,
                temperature=0.5,
                max_tokens=1500
            )

            # Kiểm tra xem LLM có trả về None (lỗi API hoặc nội dung trống) hay không.
            if response is None:
                logger.warning(t('report.sectionIterNone', title=section.title, iteration=iteration + 1))
                # Nếu vẫn còn lượt lặp, hãy thêm thông báo và thử lại.
                if iteration < max_iterations - 1:
                    messages.append({"role": "assistant", "content": "(Phản hồi trống)"})
                    messages.append({"role": "user", "content": "Hãy tiếp tục tạo nội dung."})
                    continue
                # Lần lặp cuối cùng cũng trả về None, do đó vòng lặp thoát ra và buộc phải dừng lại.
                break

            logger.debug(f"Phản hồi của LLM: {response[:200]}...")

            # Phân tích một lần, tái sử dụng kết quả.
            tool_calls = self._parse_tool_calls(response)
            has_tool_calls = bool(tool_calls)
            has_final_answer = "Final Answer:" in response

            # ── Xử lý xung đột: LLM xuất ra cả các lệnh gọi công cụ và Final Answer ──
            if has_tool_calls and has_final_answer:
                conflict_retries += 1
                logger.warning(
                    t('report.sectionConflict', title=section.title, iteration=iteration+1, conflictCount=conflict_retries)
                )

                if conflict_retries <= 2:
                    # Hai phương án phản hồi đầu tiên: loại bỏ phản hồi hiện tại và yêu cầu LLM phản hồi lại.
                    messages.append({"role": "assistant", "content": self._truncate_text(response, max_chars=1200)})
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Lỗi định dạng] Bạn đã bao gồm cả lệnh gọi công cụ và [thông tin khác] trong cùng một câu trả lời. Final Answer，Điều này không được phép.\n"
                            "Mỗi câu trả lời chỉ có thể thực hiện một trong hai điều sau:\n"
                            "- Gọi một công cụ (xuất ra khối `<tool_call>`, không viết 'Final Answer')\n"
                            "- Xuất nội dung cuối cùng (bắt đầu bằng 'Final Answer:', không bao gồm `<tool_call>`)\n"
                            "Vui lòng trả lời lại, và chỉ thực hiện một trong hai câu hỏi."
                        ),
                    })
                    continue
                else:
                    # Lần thứ ba: Hạ cấp quá trình xử lý, cắt bớt về lệnh gọi công cụ đầu tiên và buộc thực thi.
                    logger.warning(
                        t('report.sectionConflictDowngrade', title=section.title, conflictCount=conflict_retries)
                    )
                    first_tool_end = response.find('</tool_call>')
                    if first_tool_end != -1:
                        response = response[:first_tool_end + len('</tool_call>')]
                        tool_calls = self._parse_tool_calls(response)
                        has_tool_calls = bool(tool_calls)
                    has_final_answer = False
                    conflict_retries = 0

            # Ghi lại nhật ký phản hồi LLM
            if self.report_logger:
                self.report_logger.log_llm_response(
                    section_title=section.title,
                    section_index=section_index,
                    response=response,
                    iteration=iteration + 1,
                    has_tool_calls=has_tool_calls,
                    has_final_answer=has_final_answer
                )

            # -- Trường hợp 1: LLM đưa ra kết quả cuối cùng --
            if has_final_answer:
                # Công cụ chưa được gọi đủ số lần; yêu cầu bị từ chối và cần gọi lại công cụ thêm lần nữa.
                if tool_calls_count < min_tool_calls:
                    messages.append({"role": "assistant", "content": self._truncate_text(response, max_chars=1200)})
                    unused_tools = all_tools - used_tools
                    unused_hint = f"(Các công cụ này chưa được dùng, khuyến nghị thử: {', '.join(unused_tools)})" if unused_tools else ""
                    messages.append({
                        "role": "user",
                        "content": REACT_INSUFFICIENT_TOOLS_MSG.format(
                            tool_calls_count=tool_calls_count,
                            min_tool_calls=min_tool_calls,
                            unused_hint=unused_hint,
                        ),
                    })
                    continue

                # Kết thúc bình thường
                final_answer = response.split("Final Answer:")[-1].strip()
                logger.info(t('report.sectionGenDone', title=section.title, count=tool_calls_count))

                if self.report_logger:
                    self.report_logger.log_section_content(
                        section_title=section.title,
                        section_index=section_index,
                        content=final_answer,
                        tool_calls_count=tool_calls_count
                    )
                return final_answer

            # -- Kịch bản 2: LLM cố gắng gọi các công cụ --
            if has_tool_calls:
                # Đã hết giới hạn công cụ → Thông báo rõ ràng và yêu cầu câu trả lời cuối cùng.
                if tool_calls_count >= self.MAX_TOOL_CALLS_PER_SECTION:
                    messages.append({"role": "assistant", "content": self._truncate_text(response, max_chars=1200)})
                    messages.append({
                        "role": "user",
                        "content": REACT_TOOL_LIMIT_MSG.format(
                            tool_calls_count=tool_calls_count,
                            max_tool_calls=self.MAX_TOOL_CALLS_PER_SECTION,
                        ),
                    })
                    continue

                # Chỉ lệnh gọi công cụ đầu tiên được thực thi.
                call = tool_calls[0]
                if len(tool_calls) > 1:
                    logger.info(t('report.multiToolOnlyFirst', total=len(tool_calls), toolName=call['name']))

                if self.report_logger:
                    self.report_logger.log_tool_call(
                        section_title=section.title,
                        section_index=section_index,
                        tool_name=call["name"],
                        parameters=call.get("parameters", {}),
                        iteration=iteration + 1
                    )

                result = self._execute_tool(
                    call["name"],
                    call.get("parameters", {}),
                    report_context=report_context
                )

                if self.report_logger:
                    self.report_logger.log_tool_result(
                        section_title=section.title,
                        section_index=section_index,
                        tool_name=call["name"],
                        result=result,
                        iteration=iteration + 1
                    )

                tool_calls_count += 1
                used_tools.add(call['name'])

                # Xây dựng các chú thích công cụ chưa được sử dụng
                unused_tools = all_tools - used_tools
                unused_hint = ""
                if unused_tools and tool_calls_count < self.MAX_TOOL_CALLS_PER_SECTION:
                    unused_hint = REACT_UNUSED_TOOLS_HINT.format(unused_list="、".join(unused_tools))

                messages.append({"role": "assistant", "content": self._truncate_text(response, max_chars=1200)})
                messages.append({
                    "role": "user",
                    "content": REACT_OBSERVATION_TEMPLATE.format(
                        tool_name=call["name"],
                        result=self._truncate_text(result, max_chars=1500),
                        tool_calls_count=tool_calls_count,
                        max_tool_calls=self.MAX_TOOL_CALLS_PER_SECTION,
                        used_tools_str=", ".join(used_tools),
                        unused_hint=unused_hint,
                    ),
                })
                continue

            # -- Kịch bản 3: Không có lệnh gọi công cụ hoặc Câu trả lời cuối cùng --
            messages.append({"role": "assistant", "content": self._truncate_text(response, max_chars=1200)})

            if tool_calls_count < min_tool_calls:
                # Công cụ này chưa được sử dụng đủ nhiều; chúng tôi đề xuất những công cụ mà bạn chưa từng dùng trước đây.
                unused_tools = all_tools - used_tools
                unused_hint = f"（Những công cụ này hiện chưa được sử dụng; tôi khuyên bạn nên thử chúng.: {', '.join(unused_tools)}）" if unused_tools else ""

                messages.append({
                    "role": "user",
                    "content": REACT_INSUFFICIENT_TOOLS_MSG_ALT.format(
                        tool_calls_count=tool_calls_count,
                        min_tool_calls=min_tool_calls,
                        unused_hint=unused_hint,
                    ),
                })
                continue

            # Lệnh gọi công cụ là đủ; LLM xuất ra nội dung nhưng không có tiền tố "Câu trả lời cuối cùng:".
            # Sử dụng trực tiếp nội dung này làm câu trả lời cuối cùng; không còn vòng lặp trống nữa.
            logger.info(t('report.sectionNoPrefix', title=section.title, count=tool_calls_count))
            final_answer = response.strip()

            if self.report_logger:
                self.report_logger.log_section_content(
                    section_title=section.title,
                    section_index=section_index,
                    content=final_answer,
                    tool_calls_count=tool_calls_count
                )
            return final_answer
        
        # Khi đạt đến số lần lặp tối đa, buộc phải tạo nội dung mới.
        logger.warning(t('report.sectionMaxIter', title=section.title))
        messages.append({"role": "user", "content": REACT_FORCE_FINAL_MSG})
        
        messages = self._fit_messages_to_budget(messages)
        response = self.llm.chat(
            messages=messages,
            temperature=0.5,
            max_tokens=1200
        )

        # Kiểm tra xem LLM có trả về None khi bị buộc chấm dứt hoạt động hay không.
        if response is None:
            logger.error(t('report.sectionForceFailed', title=section.title))
            final_answer = t('report.sectionGenFailedContent')
        elif "Final Answer:" in response:
            final_answer = response.split("Final Answer:")[-1].strip()
        else:
            final_answer = response
        
        # Ghi lại nội dung chương và tạo nhật ký hoàn thành.
        if self.report_logger:
            self.report_logger.log_section_content(
                section_title=section.title,
                section_index=section_index,
                content=final_answer,
                tool_calls_count=tool_calls_count
            )
        
        return final_answer
    
    def generate_report(
        self, 
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
        report_id: Optional[str] = None
    ) -> Report:
        """
        Tạo báo cáo hoàn chỉnh (xuất dữ liệu theo thời gian thực từng chương)
        Mỗi chương được lưu vào một thư mục ngay sau khi tạo xong, mà không cần chờ toàn bộ báo cáo hoàn tất.
        Cấu trúc tập tin:
        reports/{report_id}/
            meta.json       - Siêu dữ liệu báo cáo
            outline.json    - Tóm tắt báo cáo
            progress.json   - Tiến bộ thế hệ
            section_01.md   - Chương 1
            section_02.md   - Chương 2
            ...
            full_report.md  - Báo cáo đầy đủ
        
        Args:
            progress_callback: hàm gọi lại tiến độ (stage, progress, message)
            report_id: ReportID（Tùy chọn, sẽ được tạo tự động nếu không được tải lên)
            
        Returns:
            Report: Báo cáo đầy đủ
        """
        import uuid
        
        # Nếu không cung cấp report_id, hệ thống sẽ tự động tạo mã này.
        if not report_id:
            report_id = f"report_{uuid.uuid4().hex[:12]}"
        start_time = datetime.now()
        
        report = Report(
            report_id=report_id,
            simulation_id=self.simulation_id,
            graph_id=self.graph_id,
            simulation_requirement=self.simulation_requirement,
            status=ReportStatus.PENDING,
            created_at=datetime.now().isoformat()
        )
        
        # Danh sách tiêu đề chương đã hoàn thành (để theo dõi tiến độ)
        completed_section_titles = []
        
        try:
            # Khởi tạo: tạo thư mục báo cáo và lưu trạng thái ban đầu
            ReportManager._ensure_report_folder(report_id)
            
            # Khởi tạo logger (log có cấu trúc agent_log.jsonl)
            self.report_logger = ReportLogger(report_id)
            self.report_logger.log_start(
                simulation_id=self.simulation_id,
                graph_id=self.graph_id,
                simulation_requirement=self.simulation_requirement
            )
            
            # Khởi tạo console logger (console_log.txt)
            self.console_logger = ReportConsoleLogger(report_id)
            
            ReportManager.update_progress(
                report_id, "pending", 0, t('progress.initReport'),
                completed_sections=[]
            )
            ReportManager.save_report(report)
            
            # Giai đoạn 1: lập dàn ý
            report.status = ReportStatus.PLANNING
            ReportManager.update_progress(
                report_id, "planning", 5, t('progress.startPlanningOutline'),
                completed_sections=[]
            )
            
            # Ghi log bắt đầu lập dàn ý
            self.report_logger.log_planning_start()
            
            if progress_callback:
                progress_callback("planning", 0, t('progress.startPlanningOutline'))
            
            outline = self.plan_outline(
                progress_callback=lambda stage, prog, msg: 
                    progress_callback(stage, prog // 5, msg) if progress_callback else None
            )
            report.outline = outline
            
            # Ghi log hoàn tất lập dàn ý
            self.report_logger.log_planning_complete(outline.to_dict())
            
            # Lưu dàn ý ra file
            ReportManager.save_outline(report_id, outline)
            ReportManager.update_progress(
                report_id, "planning", 15, t('progress.outlineDone', count=len(outline.sections)),
                completed_sections=[]
            )
            ReportManager.save_report(report)
            
            logger.info(t('report.outlineSavedToFile', reportId=report_id))
            
            # Giai đoạn 2: tạo theo từng chương (lưu theo chương)
            report.status = ReportStatus.GENERATING
            
            total_sections = len(outline.sections)
            generated_sections = []  # Lưu nội dung để làm ngữ cảnh
            
            for i, section in enumerate(outline.sections):
                section_num = i + 1
                base_progress = 20 + int((i / total_sections) * 70)
                
                # Cập nhật tiến độ
                ReportManager.update_progress(
                    report_id, "generating", base_progress,
                    t('progress.generatingSection', title=section.title, current=section_num, total=total_sections),
                    current_section=section.title,
                    completed_sections=completed_section_titles
                )

                if progress_callback:
                    progress_callback(
                        "generating",
                        base_progress,
                        t('progress.generatingSection', title=section.title, current=section_num, total=total_sections)
                    )
                
                # Tạo nội dung chương chính
                section_content = self._generate_section_react(
                    section=section,
                    outline=outline,
                    previous_sections=generated_sections,
                    progress_callback=lambda stage, prog, msg:
                        progress_callback(
                            stage, 
                            base_progress + int(prog * 0.7 / total_sections),
                            msg
                        ) if progress_callback else None,
                    section_index=section_num
                )
                
                section.content = section_content
                generated_sections.append(f"## {section.title}\n\n{section_content}")

                # Lưu chương
                ReportManager.save_section(report_id, section_num, section)
                completed_section_titles.append(section.title)

                # Ghi log hoàn tất chương
                full_section_content = f"## {section.title}\n\n{section_content}"

                if self.report_logger:
                    self.report_logger.log_section_full_complete(
                        section_title=section.title,
                        section_index=section_num,
                        full_content=full_section_content.strip()
                    )

                logger.info(t('report.sectionSaved', reportId=report_id, sectionNum=f"{section_num:02d}"))
                
                # Cập nhật tiến độ
                ReportManager.update_progress(
                    report_id, "generating", 
                    base_progress + int(70 / total_sections),
                    t('progress.sectionDone', title=section.title),
                    current_section=None,
                    completed_sections=completed_section_titles
                )
            
            # Giai đoạn 3: ghép báo cáo đầy đủ
            if progress_callback:
                progress_callback("generating", 95, t('progress.assemblingReport'))
            
            ReportManager.update_progress(
                report_id, "generating", 95, t('progress.assemblingReport'),
                completed_sections=completed_section_titles
            )
            
            # Dùng ReportManager để ghép báo cáo đầy đủ
            report.markdown_content = ReportManager.assemble_full_report(report_id, outline)
            report.status = ReportStatus.COMPLETED
            report.completed_at = datetime.now().isoformat()
            
            # Tính tổng thời gian thực thi
            total_time_seconds = (datetime.now() - start_time).total_seconds()
            
            # Ghi log hoàn tất báo cáo
            if self.report_logger:
                self.report_logger.log_report_complete(
                    total_sections=total_sections,
                    total_time_seconds=total_time_seconds
                )
            
            # Lưu báo cáo cuối
            ReportManager.save_report(report)
            ReportManager.update_progress(
                report_id, "completed", 100, t('progress.reportComplete'),
                completed_sections=completed_section_titles
            )
            
            if progress_callback:
                progress_callback("completed", 100, t('progress.reportComplete'))
            
            logger.info(t('report.reportGenDone', reportId=report_id))
            
            # Đóng console logger
            if self.console_logger:
                self.console_logger.close()
                self.console_logger = None
            
            return report
            
        except Exception as e:
            logger.error(t('report.reportGenFailed', error=str(e)))
            report.status = ReportStatus.FAILED
            report.error = str(e)
            
            # Ghi log lỗi
            if self.report_logger:
                self.report_logger.log_error(str(e), "failed")
            
            # Lưu trạng thái thất bại
            try:
                ReportManager.save_report(report)
                ReportManager.update_progress(
                    report_id, "failed", -1, t('progress.reportFailed', error=str(e)),
                    completed_sections=completed_section_titles
                )
            except Exception:
                pass  # Bỏ qua lỗi khi lưu thất bại
            
            # Đóng console logger
            if self.console_logger:
                self.console_logger.close()
                self.console_logger = None
            
            return report
    
    def chat(
        self, 
        message: str,
        chat_history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Trò chuyện với Report Agent
        
        Trong hội thoại, Agent có thể tự gọi công cụ truy xuất để trả lời câu hỏi
        
        Args:
            message: Tin nhắn người dùng
            chat_history: Lịch sử hội thoại
            
        Returns:
            {
                "response": "Câu trả lời của Agent",
                "tool_calls": [Danh sách công cụ đã gọi],
                "sources": [Nguồn thông tin]
            }
        """
        logger.info(t('report.agentChat', message=message[:50]))
        
        chat_history = chat_history or []
        
        # Lấy nội dung báo cáo đã được tạo
        report_content = ""
        try:
            report = ReportManager.get_report_by_simulation(self.simulation_id)
            if report and report.markdown_content:
                # Giới hạn độ dài báo cáo để tránh context quá dài
                report_content = report.markdown_content[:15000]
                if len(report.markdown_content) > 15000:
                    report_content += "\n\n... [Nội dung báo cáo đã được cắt bớt] ..."
        except Exception as e:
            logger.warning(t('report.fetchReportFailed', error=e))
        
        system_prompt = CHAT_SYSTEM_PROMPT_TEMPLATE.format(
            simulation_requirement=self.simulation_requirement,
            report_content=report_content if report_content else "(Chưa có báo cáo)",
            tools_description=self._get_tools_description(),
        )
        system_prompt = f"{system_prompt}\n\n{get_language_instruction()}"

        # Tạo messages
        messages = [{"role": "system", "content": system_prompt}]
        
        # Thêm lịch sử hội thoại
        for h in chat_history[-10:]:  # Giới hạn lịch sử
            messages.append(h)
        
        # Thêm tin nhắn người dùng
        messages.append({
            "role": "user", 
            "content": message
        })
        
        # Vòng lặp ReACT (bản rút gọn)
        tool_calls_made = []
        max_iterations = 2  # Giảm số vòng lặp
        
        for iteration in range(max_iterations):
            response = self.llm.chat(
                messages=messages,
                temperature=0.5
            )
            
            # Phân tích tool calls
            tool_calls = self._parse_tool_calls(response)
            
            if not tool_calls:
                # Không có tool call → trả thẳng phản hồi
                clean_response = re.sub(r'<tool_call>.*?</tool_call>', '', response, flags=re.DOTALL)
                clean_response = re.sub(r'\[TOOL_CALL\].*?\)', '', clean_response)
                
                return {
                    "response": clean_response.strip(),
                    "tool_calls": tool_calls_made,
                    "sources": [tc.get("parameters", {}).get("query", "") for tc in tool_calls_made]
                }
            
            # Thực thi tool calls (giới hạn số lượng)
            tool_results = []
            for call in tool_calls[:1]:  # Mỗi vòng tối đa 1 tool call
                if len(tool_calls_made) >= self.MAX_TOOL_CALLS_PER_CHAT:
                    break
                result = self._execute_tool(call["name"], call.get("parameters", {}))
                tool_results.append({
                    "tool": call["name"],
                    "result": result[:1500]  # Giới hạn độ dài kết quả
                })
                tool_calls_made.append(call)
            
            # Đưa kết quả vào messages
            messages.append({"role": "assistant", "content": response})
            observation = "\n".join([f"[Kết quả {r['tool']}]\n{r['result']}" for r in tool_results])
            messages.append({
                "role": "user",
                "content": observation + CHAT_OBSERVATION_SUFFIX
            })
        
        # Đạt số vòng tối đa → lấy phản hồi cuối
        final_response = self.llm.chat(
            messages=messages,
            temperature=0.5
        )
        
        # Làm sạch phản hồi
        clean_response = re.sub(r'<tool_call>.*?</tool_call>', '', final_response, flags=re.DOTALL)
        clean_response = re.sub(r'\[TOOL_CALL\].*?\)', '', clean_response)
        
        return {
            "response": clean_response.strip(),
            "tool_calls": tool_calls_made,
            "sources": [tc.get("parameters", {}).get("query", "") for tc in tool_calls_made]
        }


class ReportManager:
    """
    Trình quản lý báo cáo
    
    Chịu trách nhiệm lưu trữ bền vững và truy xuất báo cáo
    
    Cấu trúc file (xuất theo từng chương):
    reports/
      {report_id}/
        meta.json          - Metadata và trạng thái báo cáo
        outline.json       - Dàn ý báo cáo
        progress.json      - Tiến độ tạo
        section_01.md      - Chương 1
        section_02.md      - Chương 2
        ...
        full_report.md     - Báo cáo đầy đủ
    """
    
    # Thư mục lưu báo cáo
    REPORTS_DIR = os.path.join(Config.UPLOAD_FOLDER, 'reports')
    
    @classmethod
    def _ensure_reports_dir(cls):
        """Đảm bảo thư mục gốc của báo cáo tồn tại"""
        os.makedirs(cls.REPORTS_DIR, exist_ok=True)
    
    @classmethod
    def _get_report_folder(cls, report_id: str) -> str:
        """Lấy đường dẫn thư mục báo cáo"""
        return os.path.join(cls.REPORTS_DIR, report_id)
    
    @classmethod
    def _ensure_report_folder(cls, report_id: str) -> str:
        """Đảm bảo thư mục báo cáo tồn tại và trả về đường dẫn"""
        folder = cls._get_report_folder(report_id)
        os.makedirs(folder, exist_ok=True)
        return folder
    
    @classmethod
    def _get_report_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file metadata báo cáo"""
        return os.path.join(cls._get_report_folder(report_id), "meta.json")
    
    @classmethod
    def _get_report_markdown_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file Markdown báo cáo đầy đủ"""
        return os.path.join(cls._get_report_folder(report_id), "full_report.md")
    
    @classmethod
    def _get_outline_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file dàn ý"""
        return os.path.join(cls._get_report_folder(report_id), "outline.json")
    
    @classmethod
    def _get_progress_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file tiến độ"""
        return os.path.join(cls._get_report_folder(report_id), "progress.json")
    
    @classmethod
    def _get_section_path(cls, report_id: str, section_index: int) -> str:
        """Lấy đường dẫn file Markdown của chương"""
        return os.path.join(cls._get_report_folder(report_id), f"section_{section_index:02d}.md")
    
    @classmethod
    def _get_agent_log_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file log Agent"""
        return os.path.join(cls._get_report_folder(report_id), "agent_log.jsonl")
    
    @classmethod
    def _get_console_log_path(cls, report_id: str) -> str:
        """Lấy đường dẫn file log console"""
        return os.path.join(cls._get_report_folder(report_id), "console_log.txt")
    
    @classmethod
    def get_console_log(cls, report_id: str, from_line: int = 0) -> Dict[str, Any]:
        """
        Lấy nội dung log console
        
        Đây là log output dạng console trong quá trình tạo báo cáo (INFO, WARNING, ...),
        khác với log có cấu trúc trong agent_log.jsonl.
        
        Args:
            report_id: ID báo cáo
            from_line: Đọc từ dòng thứ mấy (để lấy tăng dần; 0 = từ đầu)
            
        Returns:
            {
                "logs": [Danh sách dòng log],
                "total_lines": Tổng số dòng,
                "from_line": Dòng bắt đầu,
                "has_more": Còn log hay không
            }
        """
        log_path = cls._get_console_log_path(report_id)
        
        if not os.path.exists(log_path):
            return {
                "logs": [],
                "total_lines": 0,
                "from_line": 0,
                "has_more": False
            }
        
        logs = []
        total_lines = 0
        
        with open(log_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                total_lines = i + 1
                if i >= from_line:
                    # Giữ nguyên dòng log gốc, bỏ ký tự xuống dòng ở cuối
                    logs.append(line.rstrip('\n\r'))
        
        return {
            "logs": logs,
            "total_lines": total_lines,
            "from_line": from_line,
            "has_more": False  # Đã đọc tới cuối
        }
    
    @classmethod
    def get_console_log_stream(cls, report_id: str) -> List[str]:
        """
        Lấy toàn bộ log console (lấy một lần tất cả)
        
        Args:
            report_id: ID báo cáo
            
        Returns:
            Danh sách dòng log
        """
        result = cls.get_console_log(report_id, from_line=0)
        return result["logs"]
    
    @classmethod
    def get_agent_log(cls, report_id: str, from_line: int = 0) -> Dict[str, Any]:
        """
        Lấy nội dung log Agent
        
        Args:
            report_id: ID báo cáo
            from_line: Đọc từ dòng thứ mấy (để lấy tăng dần; 0 = từ đầu)
            
        Returns:
            {
                "logs": [Danh sách bản ghi log],
                "total_lines": Tổng số dòng,
                "from_line": Dòng bắt đầu,
                "has_more": Còn log hay không
            }
        """
        log_path = cls._get_agent_log_path(report_id)
        
        if not os.path.exists(log_path):
            return {
                "logs": [],
                "total_lines": 0,
                "from_line": 0,
                "has_more": False
            }
        
        logs = []
        total_lines = 0
        
        with open(log_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                total_lines = i + 1
                if i >= from_line:
                    try:
                        log_entry = json.loads(line.strip())
                        logs.append(log_entry)
                    except json.JSONDecodeError:
                        # Bỏ qua các dòng parse thất bại
                        continue
        
        return {
            "logs": logs,
            "total_lines": total_lines,
            "from_line": from_line,
            "has_more": False  # Đã đọc tới cuối
        }
    
    @classmethod
    def get_agent_log_stream(cls, report_id: str) -> List[Dict[str, Any]]:
        """
        Lấy toàn bộ log Agent (lấy một lần tất cả)
        
        Args:
            report_id: ID báo cáo
            
        Returns:
            Danh sách bản ghi log
        """
        result = cls.get_agent_log(report_id, from_line=0)
        return result["logs"]
    
    @classmethod
    def save_outline(cls, report_id: str, outline: ReportOutline) -> None:
        """
        Lưu dàn ý báo cáo
        
        Được gọi ngay sau khi hoàn tất giai đoạn lập kế hoạch
        """
        cls._ensure_report_folder(report_id)
        
        with open(cls._get_outline_path(report_id), 'w', encoding='utf-8') as f:
            json.dump(outline.to_dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(t('report.outlineSaved', reportId=report_id))
    
    @classmethod
    def save_section(
        cls,
        report_id: str,
        section_index: int,
        section: ReportSection
    ) -> str:
        """
        Lưu một chương

        Được gọi ngay sau khi mỗi chương được tạo xong, để xuất theo từng chương

        Args:
            report_id: ID báo cáo
            section_index: Chỉ số chương (bắt đầu từ 1)
            section: Đối tượng chương

        Returns:
            Đường dẫn file đã lưu
        """
        cls._ensure_report_folder(report_id)

        # Tạo nội dung Markdown chương - làm sạch tiêu đề bị trùng có thể xuất hiện
        cleaned_content = cls._clean_section_content(section.content, section.title)
        md_content = f"## {section.title}\n\n"
        if cleaned_content:
            md_content += f"{cleaned_content}\n\n"

        # Lưu file
        file_suffix = f"section_{section_index:02d}.md"
        file_path = os.path.join(cls._get_report_folder(report_id), file_suffix)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(md_content)

        logger.info(t('report.sectionFileSaved', reportId=report_id, fileSuffix=file_suffix))
        return file_path
    
    @classmethod
    def _clean_section_content(cls, content: str, section_title: str) -> str:
        """
        Làm sạch nội dung chương
        
        1. Loại bỏ dòng tiêu đề Markdown bị trùng với tiêu đề chương ở đầu nội dung
        2. Chuyển mọi tiêu đề cấp ### trở xuống thành chữ đậm
        
        Args:
            content: Nội dung gốc
            section_title: Tiêu đề chương
            
        Returns:
            Nội dung sau khi làm sạch
        """
        import re
        
        if not content:
            return content
        
        content = content.strip()
        lines = content.split('\n')
        cleaned_lines = []
        skip_next_empty = False
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Kiểm tra có phải dòng tiêu đề Markdown không
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            
            if heading_match:
                level = len(heading_match.group(1))
                title_text = heading_match.group(2).strip()
                
                # Kiểm tra tiêu đề có trùng với tiêu đề chương không (bỏ qua trùng trong 5 dòng đầu)
                if i < 5:
                    if title_text == section_title or title_text.replace(' ', '') == section_title.replace(' ', ''):
                        skip_next_empty = True
                        continue
                
                # Chuyển mọi cấp tiêu đề (#, ##, ###, ####, ...) thành chữ đậm
                # Vì tiêu đề chương do hệ thống thêm, nội dung không nên có tiêu đề
                cleaned_lines.append(f"**{title_text}**")
                cleaned_lines.append("")  # Thêm dòng trống
                continue
            
            # Nếu dòng trước là tiêu đề bị bỏ qua và dòng hiện tại rỗng thì cũng bỏ qua
            if skip_next_empty and stripped == '':
                skip_next_empty = False
                continue
            
            skip_next_empty = False
            cleaned_lines.append(line)
        
        # Loại bỏ các dòng trống ở đầu
        while cleaned_lines and cleaned_lines[0].strip() == '':
            cleaned_lines.pop(0)
        
        # Loại bỏ đường phân cách ở đầu
        while cleaned_lines and cleaned_lines[0].strip() in ['---', '***', '___']:
            cleaned_lines.pop(0)
            # Đồng thời loại bỏ các dòng trống sau đường phân cách
            while cleaned_lines and cleaned_lines[0].strip() == '':
                cleaned_lines.pop(0)
        
        return '\n'.join(cleaned_lines)
    
    @classmethod
    def update_progress(
        cls, 
        report_id: str, 
        status: str, 
        progress: int, 
        message: str,
        current_section: str = None,
        completed_sections: List[str] = None
    ) -> None:
        """
        Cập nhật tiến độ tạo báo cáo
        
        Frontend có thể đọc progress.json để lấy tiến độ thời gian thực
        """
        cls._ensure_report_folder(report_id)
        
        progress_data = {
            "status": status,
            "progress": progress,
            "message": message,
            "current_section": current_section,
            "completed_sections": completed_sections or [],
            "updated_at": datetime.now().isoformat()
        }
        
        with open(cls._get_progress_path(report_id), 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def get_progress(cls, report_id: str) -> Optional[Dict[str, Any]]:
        """Lấy tiến độ tạo báo cáo"""
        path = cls._get_progress_path(report_id)
        
        if not os.path.exists(path):
            return None
        
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @classmethod
    def get_generated_sections(cls, report_id: str) -> List[Dict[str, Any]]:
        """
        Lấy danh sách các chương đã tạo
        
        Trả về thông tin tất cả file chương đã được lưu
        """
        folder = cls._get_report_folder(report_id)
        
        if not os.path.exists(folder):
            return []
        
        sections = []
        for filename in sorted(os.listdir(folder)):
            if filename.startswith('section_') and filename.endswith('.md'):
                file_path = os.path.join(folder, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Parse chỉ số chương từ tên file
                parts = filename.replace('.md', '').split('_')
                section_index = int(parts[1])

                sections.append({
                    "filename": filename,
                    "section_index": section_index,
                    "content": content
                })

        return sections
    
    @classmethod
    def assemble_full_report(cls, report_id: str, outline: ReportOutline) -> str:
        """
        Ghép báo cáo đầy đủ
        
        Ghép từ các file chương đã lưu và làm sạch vấn đề tiêu đề
        """
        folder = cls._get_report_folder(report_id)
        
        # Tạo phần đầu báo cáo
        md_content = f"# {outline.title}\n\n"
        md_content += f"> {outline.summary}\n\n"
        md_content += f"---\n\n"
        
        # Đọc tất cả file chương theo thứ tự
        sections = cls.get_generated_sections(report_id)
        for section_info in sections:
            md_content += section_info["content"]
        
        # Hậu xử lý: làm sạch vấn đề tiêu đề của toàn bộ báo cáo
        md_content = cls._post_process_report(md_content, outline)
        
        # Lưu báo cáo đầy đủ
        full_path = cls._get_report_markdown_path(report_id)
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        logger.info(t('report.fullReportAssembled', reportId=report_id))
        return md_content
    
    @classmethod
    def _post_process_report(cls, content: str, outline: ReportOutline) -> str:
        """
        Hậu xử lý nội dung báo cáo
        
        1. Loại bỏ tiêu đề bị lặp
        2. Giữ tiêu đề chính (#) và tiêu đề chương (##), bỏ các cấp tiêu đề khác (###, ####, ...)
        3. Dọn các dòng trống và đường phân cách dư thừa
        
        Args:
            content: Nội dung báo cáo gốc
            outline: Dàn ý báo cáo
            
        Returns:
            Nội dung sau khi xử lý
        """
        import re
        
        lines = content.split('\n')
        processed_lines = []
        prev_was_heading = False
        
        # Thu thập tất cả tiêu đề chương trong dàn ý
        section_titles = set()
        for section in outline.sections:
            section_titles.add(section.title)
        
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            
            # Kiểm tra có phải dòng tiêu đề không
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                
                # Kiểm tra tiêu đề trùng (tiêu đề giống nhau xuất hiện trong 5 dòng gần nhất)
                is_duplicate = False
                for j in range(max(0, len(processed_lines) - 5), len(processed_lines)):
                    prev_line = processed_lines[j].strip()
                    prev_match = re.match(r'^(#{1,6})\s+(.+)$', prev_line)
                    if prev_match:
                        prev_title = prev_match.group(2).strip()
                        if prev_title == title:
                            is_duplicate = True
                            break
                
                if is_duplicate:
                    # Bỏ qua tiêu đề trùng và các dòng trống sau nó
                    i += 1
                    while i < len(lines) and lines[i].strip() == '':
                        i += 1
                    continue
                
                # Xử lý cấp tiêu đề:
                # - # (level=1) chỉ giữ tiêu đề chính của báo cáo
                # - ## (level=2) giữ tiêu đề chương
                # - ### trở xuống (level>=3) chuyển thành chữ đậm
                
                if level == 1:
                    if title == outline.title:
                        # Giữ tiêu đề chính của báo cáo
                        processed_lines.append(line)
                        prev_was_heading = True
                    elif title in section_titles:
                        # Tiêu đề chương dùng nhầm # → sửa thành ##
                        processed_lines.append(f"## {title}")
                        prev_was_heading = True
                    else:
                        # Tiêu đề cấp 1 khác → chuyển thành chữ đậm
                        processed_lines.append(f"**{title}**")
                        processed_lines.append("")
                        prev_was_heading = False
                elif level == 2:
                    if title in section_titles or title == outline.title:
                        # Giữ tiêu đề chương
                        processed_lines.append(line)
                        prev_was_heading = True
                    else:
                        # Tiêu đề cấp 2 không phải chương → chuyển thành chữ đậm
                        processed_lines.append(f"**{title}**")
                        processed_lines.append("")
                        prev_was_heading = False
                else:
                    # ### trở xuống → chuyển thành chữ đậm
                    processed_lines.append(f"**{title}**")
                    processed_lines.append("")
                    prev_was_heading = False
                
                i += 1
                continue
            
            elif stripped == '---' and prev_was_heading:
                # Bỏ qua đường phân cách ngay sau tiêu đề
                i += 1
                continue
            
            elif stripped == '' and prev_was_heading:
                # Sau tiêu đề chỉ giữ tối đa một dòng trống
                if processed_lines and processed_lines[-1].strip() != '':
                    processed_lines.append(line)
                prev_was_heading = False
            
            else:
                processed_lines.append(line)
                prev_was_heading = False
            
            i += 1
        
        # Dọn các chuỗi dòng trống liên tiếp (giữ tối đa 2 dòng)
        result_lines = []
        empty_count = 0
        for line in processed_lines:
            if line.strip() == '':
                empty_count += 1
                if empty_count <= 2:
                    result_lines.append(line)
            else:
                empty_count = 0
                result_lines.append(line)
        
        return '\n'.join(result_lines)
    
    @classmethod
    def save_report(cls, report: Report) -> None:
        """Lưu metadata và báo cáo đầy đủ"""
        cls._ensure_report_folder(report.report_id)
        
        # Lưu metadata JSON
        with open(cls._get_report_path(report.report_id), 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        
        # Lưu dàn ý
        if report.outline:
            cls.save_outline(report.report_id, report.outline)
        
        # Lưu báo cáo Markdown đầy đủ
        if report.markdown_content:
            with open(cls._get_report_markdown_path(report.report_id), 'w', encoding='utf-8') as f:
                f.write(report.markdown_content)
        
        logger.info(t('report.reportSaved', reportId=report.report_id))
    
    @classmethod
    def get_report(cls, report_id: str) -> Optional[Report]:
        """Lấy báo cáo"""
        path = cls._get_report_path(report_id)
        
        if not os.path.exists(path):
            # Tương thích định dạng cũ: kiểm tra file lưu trực tiếp trong reports/
            old_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.json")
            if os.path.exists(old_path):
                path = old_path
            else:
                return None
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Dựng lại đối tượng Report
        outline = None
        if data.get('outline'):
            outline_data = data['outline']
            sections = []
            for s in outline_data.get('sections', []):
                sections.append(ReportSection(
                    title=s['title'],
                    content=s.get('content', '')
                ))
            outline = ReportOutline(
                title=outline_data['title'],
                summary=outline_data['summary'],
                sections=sections
            )
        
        # Nếu markdown_content rỗng, thử đọc từ full_report.md
        markdown_content = data.get('markdown_content', '')
        if not markdown_content:
            full_report_path = cls._get_report_markdown_path(report_id)
            if os.path.exists(full_report_path):
                with open(full_report_path, 'r', encoding='utf-8') as f:
                    markdown_content = f.read()
        
        return Report(
            report_id=data['report_id'],
            simulation_id=data['simulation_id'],
            graph_id=data['graph_id'],
            simulation_requirement=data['simulation_requirement'],
            status=ReportStatus(data['status']),
            outline=outline,
            markdown_content=markdown_content,
            created_at=data.get('created_at', ''),
            completed_at=data.get('completed_at', ''),
            error=data.get('error')
        )
    
    @classmethod
    def get_report_by_simulation(cls, simulation_id: str) -> Optional[Report]:
        """Lấy báo cáo theo simulation_id"""
        cls._ensure_reports_dir()
        
        for item in os.listdir(cls.REPORTS_DIR):
            item_path = os.path.join(cls.REPORTS_DIR, item)
            # Định dạng mới: thư mục
            if os.path.isdir(item_path):
                report = cls.get_report(item)
                if report and report.simulation_id == simulation_id:
                    return report
            # Tương thích định dạng cũ: file JSON
            elif item.endswith('.json'):
                report_id = item[:-5]
                report = cls.get_report(report_id)
                if report and report.simulation_id == simulation_id:
                    return report
        
        return None
    
    @classmethod
    def list_reports(cls, simulation_id: Optional[str] = None, limit: int = 50) -> List[Report]:
        """Liệt kê báo cáo"""
        cls._ensure_reports_dir()
        
        reports = []
        for item in os.listdir(cls.REPORTS_DIR):
            item_path = os.path.join(cls.REPORTS_DIR, item)
            # Định dạng mới: thư mục
            if os.path.isdir(item_path):
                report = cls.get_report(item)
                if report:
                    if simulation_id is None or report.simulation_id == simulation_id:
                        reports.append(report)
            # Tương thích định dạng cũ: file JSON
            elif item.endswith('.json'):
                report_id = item[:-5]
                report = cls.get_report(report_id)
                if report:
                    if simulation_id is None or report.simulation_id == simulation_id:
                        reports.append(report)
        
        # Sắp xếp theo thời gian tạo giảm dần
        reports.sort(key=lambda r: r.created_at, reverse=True)
        
        return reports[:limit]
    
    @classmethod
    def delete_report(cls, report_id: str) -> bool:
        """Xóa báo cáo (cả thư mục)"""
        import shutil
        
        folder_path = cls._get_report_folder(report_id)
        
        # Định dạng mới: xóa cả thư mục
        if os.path.exists(folder_path) and os.path.isdir(folder_path):
            shutil.rmtree(folder_path)
            logger.info(t('report.reportFolderDeleted', reportId=report_id))
            return True
        
        # Tương thích định dạng cũ: xóa file đơn lẻ
        deleted = False
        old_json_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.json")
        old_md_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.md")
        
        if os.path.exists(old_json_path):
            os.remove(old_json_path)
            deleted = True
        if os.path.exists(old_md_path):
            os.remove(old_md_path)
            deleted = True
        
        return deleted
