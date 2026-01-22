"""
Events Catalog - Centralized Innovation Events Database

This module contains all innovation events used across the analysis notebooks:
- Tesla Events
- NVIDIA Events
- Apple Events
- Innovation Sector Events
- Healthcare Sector Events

Usage:
    from src.data.events_catalog import (
        TESLA_EVENTS,
        NVIDIA_EVENTS,
        APPLE_EVENTS,
        TECH_SECTOR_EVENTS,
        HEALTHCARE_DRUG_EVENTS,
        HEALTHCARE_TECH_EVENTS,
        get_all_healthcare_events,
    )
"""

# =============================================================================
# TESLA INNOVATION EVENTS
# =============================================================================

TESLA_EVENTS = {
    'Autopilot Announcement': {
        'date': '2014-10-10',
        'ticker': 'TSLA',
        'description': 'Tesla announced that all new vehicles would be equipped with Autopilot hardware, enabling semi-autonomous driving features and pioneering the path to full self-driving.',
        'source': 'https://www.reuters.com/article/business/tesla-unveils-all-wheel-drive-model-s-autopilot-features-idUSKCN0HZ07N/',
        'domain': 'Autonomous Driving',
        'event_type': 'Product Announcement'
    },
    'Model 3 First Deliveries': {
        'date': '2017-07-28',
        'ticker': 'TSLA',
        'description': 'Tesla delivered the first 30 Model 3 vehicles at a handover event, beginning production of the highly anticipated mass-market electric car.',
        'source': 'https://techcrunch.com/2017/07/02/tesla-to-deliver-the-model-3-to-its-first-batch-of-customers-on-july-28/',
        'domain': 'Electric Vehicles',
        'event_type': 'Product Launch'
    },
    'Cybertruck Reveal': {
        'date': '2019-11-21',
        'ticker': 'TSLA',
        'description': 'Tesla unveiled the Cybertruck, a revolutionary all-electric pickup truck with a futuristic stainless steel exoskeleton design that broke automotive conventions.',
        'source': 'https://www.cnbc.com/2019/11/21/tesla-cybertruck-unveiled.html',
        'domain': 'Electric Vehicles',
        'event_type': 'Product Reveal'
    },
    'Tesla Bot Announcement': {
        'date': '2021-08-19',
        'ticker': 'TSLA',
        'description': "At AI Day, Tesla announced Optimus (Tesla Bot), a humanoid robot designed to perform dangerous, repetitive, or boring tasks, leveraging Tesla's AI and autopilot expertise.",
        'source': 'https://en.wikipedia.org/wiki/Optimus_(robot)#:~:text=Optimus%2C%20also%20known%20as%20Tesla,prototype%20was%20shown%20in%202022.',
        'domain': 'Robotics/AI',
        'event_type': 'Product Announcement'
    },
    'Dojo Supercomputer Announcement': {
        'date': '2021-08-19',
        'ticker': 'TSLA',
        'description': 'At AI Day, Tesla officially unveiled Dojo, its custom AI supercomputer designed for training neural networks on massive amounts of video data for Full Self-Driving development.',
        'source': 'https://www.youtube.com/watch?v=j0z4FweCy4M',
        'domain': 'AI Infrastructure',
        'event_type': 'Technology Announcement'
    },
    'Cybertruck Deliveries Begin': {
        'date': '2023-11-30',
        'ticker': 'TSLA',
        'description': 'Tesla began delivering the Cybertruck, four years after its reveal, with the first deliveries happening at the Gigafactory Texas delivery event.',
        'source': 'https://www.tesla.com/event/cybertruck',
        'domain': 'Electric Vehicles',
        'event_type': 'Product Launch'
    },
    'Optimus Gen 2 Reveal': {
        'date': '2023-12-13',
        'ticker': 'TSLA',
        'description': 'Tesla unveiled Optimus Gen 2 humanoid robot via video update, showcasing dramatically improved motor control, walking speed, and dexterity with new hands capable of delicate tasks.',
        'source': 'https://x.com/Tesla_Optimus/status/1734759309077344737',
        'domain': 'Robotics/AI',
        'event_type': 'Product Reveal'
    },
    'FSD v12 Wide Rollout': {
        'date': '2024-03-16',
        'ticker': 'TSLA',
        'description': 'Tesla began wide rollout of FSD v12.3, the first end-to-end neural network-based Full Self-Driving system, replacing legacy code with AI trained on millions of video clips.',
        'source': 'https://electrek.co/2024/03/18/tesla-starts-rolling-out-fsd-v12-to-more-owners/',
        'domain': 'Autonomous Driving',
        'event_type': 'Software Release'
    }
}


# =============================================================================
# NVIDIA INNOVATION EVENTS
# =============================================================================

NVIDIA_EVENTS = {
    'CUDA Launch': {
        'date': '2007-06-23',
        'ticker': 'NVDA',
        'description': 'NVIDIA launched CUDA (Compute Unified Device Architecture), enabling general-purpose computing on GPUs and revolutionizing parallel computing.',
        'source': 'https://developer.download.nvidia.com/compute/cuda/1.0/NVIDIA_CUDA_Programming_Guide_1.0.pdf',
        'domain': 'GPU Computing',
        'event_type': 'Platform Launch'
    },
    'Tesla V100 Launch': {
        'date': '2017-05-10',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled the Tesla V100, featuring the first Tensor Cores designed specifically for deep learning and AI workloads.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-launches-revolutionary-volta-gpu-platform-fueling-next-era-of-ai-and-high-performance-computing',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'H100 Hopper Launch': {
        'date': '2022-03-22',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced the H100 Tensor Core GPU based on Hopper architecture, delivering breakthrough AI training and inference performance.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-next-generation-accelerated-computing-platform-nvidia-hopper-architecture',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'DGX-1 Launch': {
        'date': '2016-04-05',
        'ticker': 'NVDA',
        'description': "NVIDIA unveiled the DGX-1, the world's first deep learning supercomputer in a box, featuring 8 Tesla P100 GPUs with 170 teraflops of performance, revolutionizing AI research infrastructure.",
        'source': 'https://nvidianews.nvidia.com/news/nvidia-launches-world-s-first-deep-learning-supercomputer',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'RTX 2080 Ti Launch': {
        'date': '2018-08-20',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled the GeForce RTX 2080 Ti at Gamescom, introducing real-time ray tracing to consumer GPUs with the revolutionary Turing architecture.',
        'source': 'https://nvidianews.nvidia.com/news/10-years-in-the-making-nvidia-brings-real-time-ray-tracing-to-gamers-with-geforce-rtx',
        'domain': 'Gaming/Graphics',
        'event_type': 'Product Launch'
    },
    'A100 Ampere Launch': {
        'date': '2020-05-14',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced the A100 GPU based on Ampere architecture at GTC 2020, the largest 7nm chip ever built, delivering 20x AI performance improvement.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-nvidia-ampere-architecture',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    },
    'Arm Acquisition Announcement': {
        'date': '2020-09-13',
        'ticker': 'NVDA',
        'description': 'NVIDIA announced agreement to acquire Arm Limited from SoftBank for $40 billion, the largest semiconductor deal ever at the time. Deal later terminated in 2022.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-announces-agreement-to-acquire-arm-limited',
        'domain': 'M&A/Corporate',
        'event_type': 'Acquisition'
    },
    'Blackwell B200 Announcement': {
        'date': '2024-03-18',
        'ticker': 'NVDA',
        'description': 'NVIDIA unveiled Blackwell B200 GPU at GTC 2024, featuring 208 billion transistors with 2.5x better training performance and 5x better inference performance than H100.',
        'source': 'https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-new-era-of-computing',
        'domain': 'AI Hardware',
        'event_type': 'Product Launch'
    }
}


# =============================================================================
# APPLE INNOVATION EVENTS
# =============================================================================

APPLE_EVENTS = {
    'iPod Launch': {
        'date': '2001-10-23',
        'ticker': 'AAPL',
        'description': "Apple unveiled the original iPod with the tagline \"1,000 songs in your pocket\", revolutionizing the portable music industry and beginning Apple's consumer electronics transformation.",
        'source': 'https://www.apple.com/newsroom/2001/10/23Apple-Presents-iPod/',
        'domain': 'Consumer Electronics',
        'event_type': 'Product Launch'
    },
    'iPhone Launch': {
        'date': '2007-06-29',
        'ticker': 'AAPL',
        'description': 'Apple released the first iPhone, combining a phone, widescreen iPod, and internet device into one revolutionary product that redefined the smartphone industry.',
        'source': 'https://www.apple.com/newsroom/2007/06/28iPhone-Premieres-This-Friday-Night-at-Apple-Retail-Stores/',
        'domain': 'Mobile/Smartphone',
        'event_type': 'Product Launch'
    },
    'iPad Launch': {
        'date': '2010-04-03',
        'ticker': 'AAPL',
        'description': 'Apple launched the iPad, creating an entirely new category of mobile devices that defined the modern tablet market and changed how people consume digital content.',
        'source': 'https://www.apple.com/newsroom/2010/03/05iPad-Available-in-US-on-April-3/',
        'domain': 'Tablet Computing',
        'event_type': 'Product Launch'
    },
    'iPhone 5S Touch ID': {
        'date': '2013-09-20',
        'ticker': 'AAPL',
        'description': 'Apple released iPhone 5S featuring Touch ID, the first fingerprint sensor integrated into a smartphone home button, revolutionizing mobile security and authentication.',
        'source': 'https://www.apple.com/newsroom/2013/09/16iPhone-5s-iPhone-5c-Arrive-on-Friday-September-20/',
        'domain': 'Mobile Security',
        'event_type': 'Product Launch'
    },
    'Apple Pay Launch': {
        'date': '2014-10-20',
        'ticker': 'AAPL',
        'description': 'Apple launched Apple Pay, revolutionizing mobile payments with secure NFC technology and Touch ID authentication, transforming how consumers make purchases.',
        'source': 'https://www.apple.com/newsroom/2014/10/16Apple-Pay-Set-to-Transform-Mobile-Payments-Starting-October-20/',
        'domain': 'Mobile Payments',
        'event_type': 'Product Launch'
    },
    'AirPods Launch': {
        'date': '2016-12-13',
        'ticker': 'AAPL',
        'description': 'Apple released AirPods, wireless earbuds with the W1 chip that created a new category of truly wireless audio and became a cultural phenomenon.',
        'source': 'https://www.apple.com/newsroom/2016/12/apple-airpods-are-now-available/',
        'domain': 'Audio/Wearables',
        'event_type': 'Product Launch'
    },
    'M1 Chip Announcement': {
        'date': '2020-11-10',
        'ticker': 'AAPL',
        'description': 'Apple announced the M1 chip, the first Apple Silicon processor for Mac, marking the historic transition from Intel and delivering breakthrough performance and efficiency.',
        'source': 'https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/',
        'domain': 'Semiconductors',
        'event_type': 'Product Launch'
    },
    'Vision Pro Announcement': {
        'date': '2023-06-05',
        'ticker': 'AAPL',
        'description': 'Apple unveiled Vision Pro at WWDC 2023, a revolutionary spatial computer that seamlessly blends digital content with the physical world, entering the AR/VR market.',
        'source': 'https://www.apple.com/newsroom/2023/06/introducing-apple-vision-pro/',
        'domain': 'Spatial Computing',
        'event_type': 'Product Announcement'
    }
}


# =============================================================================
# INNOVATION SECTOR EVENTS (Cross-sector Tech Platform events)
# =============================================================================

TECH_SECTOR_EVENTS = {
    'Amazon S3 Launch': {
        'date': '2006-03-14',
        'description': 'Amazon Web Services launched S3 (Simple Storage Service), the first major AWS service that pioneered cloud storage and laid the foundation for modern cloud computing.',
        'source': 'https://aws.amazon.com/blogs/aws/amazon_s3/',
        'domain': 'Cloud Computing',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['AMZN', 'MSFT', 'GOOGL', 'ORCL'],
        'icon': '☁️'
    },
    'ASML First EUV Tools': {
        'date': '2006-08-29',
        'description': 'ASML shipped the first Extreme Ultraviolet (EUV) lithography tools to research labs, enabling the next generation of semiconductor manufacturing below 7nm.',
        'source': 'https://medium.com/@ASMLcompany/a-backgrounder-on-extreme-ultraviolet-euv-lithography-a5fccb8e99f4',
        'domain': 'Semiconductor Equipment',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['ASML', 'TSM', 'INTC', 'NVDA'],
        'icon': '🔬'
    },
    'iPhone Launch': {
        'date': '2007-06-29',
        'description': 'Apple released the first iPhone, combining a phone, widescreen iPod, and internet device into one revolutionary product that redefined the smartphone industry.',
        'source': 'https://www.apple.com/newsroom/2007/06/28iPhone-Premieres-This-Friday-Night-at-Apple-Retail-Stores/',
        'domain': 'Mobile/Smartphone',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['AAPL', 'QCOM', 'TSM', 'AVGO'],
        'icon': '📱'
    },
    'Google Chrome Beta Launch': {
        'date': '2008-09-02',
        'description': 'Google released Chrome browser beta, introducing V8 JavaScript engine and multi-process architecture that revolutionized web browsing speed and stability.',
        'source': 'https://googleblog.blogspot.com/2008/09/fresh-take-on-browser.html',
        'domain': 'Web Platform',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['GOOGL', 'MSFT', 'AAPL', 'META'],
        'icon': '🌐'
    },
    'Microsoft Azure Launch': {
        'date': '2010-02-01',
        'description': 'Microsoft launched Windows Azure (now Microsoft Azure), entering the cloud computing market and establishing the foundation for enterprise cloud services.',
        'source': 'https://www.forbes.com/sites/janakirammsv/2020/02/03/a-look-back-at-ten-years-of-microsoft-azure/',
        'domain': 'Cloud Computing',
        'event_type': 'Platform Launch',
        'primary_beneficiaries': ['MSFT', 'AMZN', 'GOOGL', 'ORCL'],
        'icon': '☁️'
    },
    'iPhone 5S Touch ID': {
        'date': '2013-09-20',
        'description': 'Apple released iPhone 5S featuring Touch ID, the first fingerprint sensor integrated into a smartphone home button, revolutionizing mobile security and authentication.',
        'source': 'https://www.apple.com/newsroom/2013/09/10Apple-Announces-iPhone-5s-The-Most-Forward-Thinking-Smartphone-in-the-World/#:~:text=PRESS%20RELEASE%20September%2010%2C%202013,the%20palm%20of%20your%20hand.',
        'domain': 'Mobile Security',
        'event_type': 'Product Launch',
        'primary_beneficiaries': ['AAPL', 'QCOM', 'TSM', 'AVGO'],
        'icon': '👆'
    },
    'TensorFlow Open-Sourced': {
        'date': '2015-11-09',
        'description': 'Google open-sourced TensorFlow, its machine learning framework, democratizing AI development and becoming the foundation for countless AI applications worldwide.',
        'source': 'https://en.wikipedia.org/wiki/TensorFlow',
        'domain': 'AI/Machine Learning',
        'event_type': 'Platform Launch',
        'primary_beneficiaries': ['GOOGL', 'NVDA', 'AMD', 'MSFT'],
        'icon': '🧠'
    },
    'Armv9 Architecture Introduced': {
        'date': '2021-03-30',
        'description': 'ARM introduced the Armv9 architecture, the next-generation CPU instruction set architecture featuring enhanced AI capabilities, improved security, and specialized compute for the AI era.',
        'source': 'https://www.arm.com/company/news/2021/03/arms-answer-to-the-future-of-ai-armv9-architecture',
        'domain': 'Semiconductor Architecture',
        'event_type': 'Technology Announcement',
        'primary_beneficiaries': ['ARM', 'AAPL', 'QCOM', 'TSM'],
        'icon': '⚙️'
    },
    'Meta LLaMA Release': {
        'date': '2023-02-24',
        'description': 'Meta released LLaMA (Large Language Model Meta AI), making powerful AI models available to researchers and democratizing AI development.',
        'source': 'https://ai.meta.com/blog/large-language-model-llama-meta-ai/',
        'domain': 'Open Source AI',
        'event_type': 'Model Release',
        'primary_beneficiaries': ['META', 'NVDA', 'AMD', 'GOOGL'],
        'icon': '🦙'
    },
    'GPT-4 Release': {
        'date': '2023-03-14',
        'description': 'OpenAI released GPT-4, a multimodal large language model with dramatically improved reasoning capabilities that set new benchmarks for AI performance.',
        'source': 'https://openai.com/index/gpt-4/',
        'domain': 'Generative AI',
        'event_type': 'Model Release',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'GOOGL', 'META'],
        'icon': '🤖'
    },
    'Microsoft Copilot Announcement': {
        'date': '2023-03-16',
        'description': 'Microsoft announced Microsoft 365 Copilot, integrating GPT-4 AI across Word, Excel, PowerPoint, and Teams, transforming enterprise productivity.',
        'source': 'https://blogs.microsoft.com/blog/2023/03/16/introducing-microsoft-365-copilot/',
        'domain': 'Enterprise AI',
        'event_type': 'Product Announcement',
        'primary_beneficiaries': ['MSFT', 'NVDA', 'CRM', 'ORCL'],
        'icon': '💼'
    },
    'Vision Pro Announcement': {
        'date': '2023-06-05',
        'description': 'Apple unveiled Vision Pro at WWDC 2023, a revolutionary spatial computer that seamlessly blends digital content with the physical world, entering the AR/VR market.',
        'source': 'https://www.apple.com/newsroom/2023/06/introducing-apple-vision-pro/',
        'domain': 'Spatial Computing',
        'event_type': 'Product Announcement',
        'primary_beneficiaries': ['AAPL', 'TSM', 'QCOM', 'AVGO'],
        'icon': '🥽'
    }
}


# =============================================================================
# HEALTHCARE SECTOR EVENTS - Drug & Treatment Innovations
# =============================================================================

HEALTHCARE_DRUG_EVENTS = {
    'First mRNA Vaccine (Comirnaty)': {
        'date': '2020-12-11',
        'description': 'FDA approves Pfizer-BioNTech Comirnaty, first-ever mRNA vaccine. Revolutionary platform technology that changed medicine.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-takes-key-action-fight-against-covid-19-issuing-emergency-use-authorization-first-covid-19',
        'domain': 'Vaccine Technology',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['PFE', 'JNJ', 'MRK', 'GSK'],
        'icon': '💉'
    },
    'Wegovy GLP-1 Weight Loss Launch': {
        'date': '2021-06-04',
        'description': 'FDA approves Novo Nordisk Wegovy (semaglutide 2.4mg), first GLP-1 for chronic weight management. Sparked $100B+ obesity drug market.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-new-drug-treatment-chronic-weight-management-first',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['NVO', 'LLY', 'AMGN'],
        'icon': '💊'
    },
    'Paxlovid Oral Antiviral Launch': {
        'date': '2021-12-22',
        'description': 'FDA authorizes Pfizer Paxlovid, first oral at-home COVID treatment. Game-changer for pandemic management.',
        'source': 'https://www.fda.gov/news-events/press-announcements/coronavirus-covid-19-update-fda-authorizes-first-oral-antiviral-treatment-covid-19',
        'domain': 'Antiviral Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['PFE', 'MRK', 'GILD'],
        'icon': '💊'
    },
    'Mounjaro (Tirzepatide) Launch': {
        'date': '2022-05-13',
        'description': 'FDA approves Eli Lilly Mounjaro, first dual GIP/GLP-1 receptor agonist. Superior efficacy sparked intense competition.',
        'source': 'https://investor.lilly.com/news-releases/news-release-details/us-fda-approves-novel-once-weekly-incretin-therapy-mounjaror',
        'domain': 'Diabetes/Obesity',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN'],
        'icon': '💊'
    },
    'Leqembi Alzheimer Approval': {
        'date': '2023-01-06',
        'description': 'FDA grants accelerated approval to Eisai/Biogen Leqembi (lecanemab), first drug proven to slow Alzheimer progression.',
        'source': 'https://investors.biogen.com/news-releases/news-release-details/fda-grants-accelerated-approval-leqembir-lecanemab-irreversible',
        'domain': 'Neurology',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'ABBV', 'REGN', 'BMY'],
        'icon': '🧠'
    },
    'Zepbound Obesity Drug Launch': {
        'date': '2023-11-08',
        'description': 'FDA approves Eli Lilly Zepbound (tirzepatide) for obesity. Showed up to 22% weight loss in trials.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-new-drug-treatment-chronic-weight-management',
        'domain': 'Obesity Treatment',
        'innovation_type': 'Drug Launch',
        'primary_beneficiaries': ['LLY', 'NVO', 'AMGN', 'VRTX'],
        'icon': '💊'
    },
    'Casgevy CRISPR Therapy Approval': {
        'date': '2023-12-08',
        'description': 'FDA approves Vertex/CRISPR Casgevy, first CRISPR gene-editing therapy. Cures sickle cell disease with single treatment.',
        'source': 'https://www.fda.gov/news-events/press-announcements/fda-approves-first-gene-therapies-treat-patients-sickle-cell-disease',
        'domain': 'Gene Therapy',
        'innovation_type': 'Platform Technology',
        'primary_beneficiaries': ['VRTX', 'REGN', 'ABBV', 'BMY'],
        'icon': '🧬'
    }
}


# =============================================================================
# HEALTHCARE SECTOR EVENTS - Technology & AI Innovations
# =============================================================================

HEALTHCARE_TECH_EVENTS = {
    'AlphaFold 2 Breakthrough': {
        'date': '2020-11-30',
        'description': 'DeepMind AlphaFold 2 solves 50-year protein folding problem with atomic accuracy. Transforms drug discovery timeline from years to days.',
        'source': 'https://deepmind.google/discover/blog/alphafold-a-solution-to-a-50-year-old-grand-challenge-in-biology/',
        'domain': 'AI Drug Discovery',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['TMO', 'DHR', 'ILMN', 'A'],
        'icon': '🔬'
    },
    'GPT-4 Medical AI Release': {
        'date': '2023-03-14',
        'description': 'OpenAI GPT-4 passes medical licensing exams and enables advanced medical image analysis. Catalyst for AI diagnostics adoption.',
        'source': 'https://openai.com/index/gpt-4/',
        'domain': 'Medical AI',
        'innovation_type': 'AI Breakthrough',
        'primary_beneficiaries': ['UNH', 'TMO', 'DHR', 'ABT'],
        'icon': '🤖'
    },
    'Da Vinci 5 Surgical Robot Launch': {
        'date': '2024-03-14',
        'description': 'Intuitive Surgical launches Da Vinci 5, next-generation robotic surgery system with force feedback and AI-powered insights.',
        'source': 'https://www.intuitive.com/en-us/about-us/newsroom/press-releases/intuitive-receives-fda-clearance-for-da-vinci-5',
        'domain': 'Surgical Robotics',
        'innovation_type': 'Device Launch',
        'primary_beneficiaries': ['ISRG', 'SYK', 'MDT', 'BSX'],
        'icon': '🦾'
    }
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_all_healthcare_events():
    """
    Get all healthcare events (drugs + tech) combined.
    
    Returns:
        dict: Combined dictionary of all healthcare events
    """
    return {**HEALTHCARE_DRUG_EVENTS, **HEALTHCARE_TECH_EVENTS}


def get_events_by_ticker(ticker: str) -> dict:
    """
    Get all events for a specific ticker across all categories.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'TSLA', 'NVDA', 'AAPL')
    
    Returns:
        dict: Events matching the ticker
    """
    ticker = ticker.upper()
    
    # Map tickers to their event dictionaries
    ticker_events_map = {
        'TSLA': TESLA_EVENTS,
        'NVDA': NVIDIA_EVENTS,
        'AAPL': APPLE_EVENTS,
    }
    
    return ticker_events_map.get(ticker, {})


def get_all_events() -> dict:
    """
    Get all events across all categories.
    
    Returns:
        dict: Dictionary with category keys and event dictionaries
    """
    return {
        'tesla': TESLA_EVENTS,
        'nvidia': NVIDIA_EVENTS,
        'apple': APPLE_EVENTS,
        'innovation_sector': TECH_SECTOR_EVENTS,
        'healthcare_drugs': HEALTHCARE_DRUG_EVENTS,
        'healthcare_tech': HEALTHCARE_TECH_EVENTS,
    }


def list_all_events_summary():
    """Print a summary of all available events."""
    print("=" * 80)
    print("EVENTS CATALOG SUMMARY")
    print("=" * 80)
    
    categories = [
        ("Tesla Events", TESLA_EVENTS, "⚡"),
        ("NVIDIA Events", NVIDIA_EVENTS, "🖥️"),
        ("Apple Events", APPLE_EVENTS, "🍎"),
        ("Innovation Sector Events", TECH_SECTOR_EVENTS, "🚀"),
        ("Healthcare Drug Events", HEALTHCARE_DRUG_EVENTS, "💊"),
        ("Healthcare Tech Events", HEALTHCARE_TECH_EVENTS, "🔬"),
    ]
    
    for name, events, icon in categories:
        print(f"\n{icon} {name} ({len(events)} events):")
        print("-" * 40)
        for event_name, info in events.items():
            print(f"  • {event_name} ({info['date']})")
    
    print("\n" + "=" * 80)


# Aliases for backwards compatibility and convenience
tesla_events = TESLA_EVENTS
nvidia_events = NVIDIA_EVENTS
apple_events = APPLE_EVENTS
innovation_events = TECH_SECTOR_EVENTS
drug_innovations = HEALTHCARE_DRUG_EVENTS
tech_innovations = HEALTHCARE_TECH_EVENTS
all_innovations = get_all_healthcare_events()
