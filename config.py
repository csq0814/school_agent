INTENT_CONFIG = {
    "学校基本信息": {
        "name": "学校基本信息",
        "description": "查询学校的基本信息，包括学校地址、邮编、校训、校风、简介等",
        "examples": [
            "学校的地址在哪里？",
            "学校的邮编是多少？",
            "河南科技学院的校训是什么？",
            "学校的校风是什么？",
            "请介绍一下河南科技学院",
            "学校的基本情况怎么样？"
        ]
    },
    "学生事务": {
        "name": "学生事务",
        "description": "咨询学生相关事务，包括四六级报名流程、考试安排、奖学金管理办法、违纪处理办法等",
        "examples": [
            "四六级怎么报名？",
            "四六级报名流程是什么？",
            "期末考试什么时候开始？",
            "考试安排是怎样的？",
            "奖学金怎么申请？",
            "奖学金管理办法有哪些？",
            "学生考试作弊会受到什么处分？",
            "违纪处理办法是什么？"
        ]
    },
    "课程教务": {
        "name": "课程教务",
        "description": "咨询课程和教务相关事项，包括课表查询、选课流程、教务相关业务等",
        "examples": [
            "这学期的课表是什么？",
            "怎么查看课表？",
            "如何进行选课？",
            "选课流程是什么？",
            "教务处的电话是多少？",
            "如何办理休学手续？"
        ]
    },
    "闲聊": {
        "name": "闲聊",
        "description": "不包含学校基本信息、学生事务、课程教务的其他对话，如日常问候、闲聊等",
        "examples": [
            "你好",
            "今天天气怎么样？",
            "你叫什么名字？",
            "你会做什么？",
            "今天心情不好",
            "推荐一些好看的电影"
        ]
    }
}

LLM_CONFIG = {
    "api_base_url": "http://1.194.201.134:50178/v1",
    "model_name": "Qwen3-32B-FP8",
    "api_key": "kJ94sWuDogW49zapnePumpVRQgFcz2O1jb3S7C35ZoHp8HRnVdz1CryyyZftsEmFHFKS4egaoY1Jyvvi",
    "temperature": 0.7,
    "max_tokens": 1024,
    "top_p": 1.0,
    "stream": True,
}

EMBEDDING_CONFIG = {
    "api_base_url": "http://1.194.201.134:50180/v1",
    "model_name": "BAAI/bgem3",
    "api_key": "123456",
    "request_timeout": 60
}

REDIS_URL = "redis://default:redis123@192.168.99.153:6379/0"

BGE_URL = "http://1.194.201.134:50183"   

MILVUS_URI = "http://192.168.99.153:19530"