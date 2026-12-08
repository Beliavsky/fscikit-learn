! SVC contracts: sklearn 1.6.1 svm/_base.py, _classes.py and bundled LIBSVM.
! Translated LIBSVM weighted SMO with optional shrinking; retained BSD notices in LICENSES/libsvm-COPYRIGHT.
module sklearn_svm
  use sklearn_model_kernels,only:rbf_kernel,polynomial_kernel,sigmoid_kernel,svm_matrix_kernel,svm_sparse_matrix_kernel
  use sklearn_nu_classification, only: nu_svc
  use sklearn_linear_svm, only: linear_svc,linear_svr
  use sklearn_common
  use sklearn_class_weight,only:class_weight_map,compute_class_weight
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_svm_probability,only:svm_bounded_random,svm_sigmoid_train,svm_sigmoid_predict,svm_multiclass_probability
  use sklearn_kernel_svm, only: svr,nu_svr,one_class_svm
  use sklearn_metrics, only: linear_kernel,accuracy_score
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_libsvm_sparse,only:svm_sorted,sparse_rows,libsvm_sparse_gram,libsvm_scale_gamma,libsvm_dense_scale_gamma,libsvm_dense_gram
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use,intrinsic::iso_fortran_env,only:real32
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_positive_inf,ieee_negative_inf
  implicit none
  private
  public :: nu_svc
  public :: linear_svc,linear_svr
  public :: svc,svr,nu_svr,one_class_svm
  public :: reset_svc_fit
  type :: binary_svm
    integer :: first=0,second=0
    real(dp), allocatable :: dual(:)
    real(dp) :: intercept=0,kkt_violation=0
    logical :: converged=.false.
    integer :: n_iter=0
  end type
  type :: svc
    procedure(svm_matrix_kernel),pointer,nopass::kernel_function=>null()
    procedure(svm_sparse_matrix_kernel),pointer,nopass::sparse_kernel_function=>null()
    real(dp) :: c=1,gamma=-1,coef0=0,tol=1.e-4_dp
    integer :: random_state=0
    logical :: probability=.false.
    real(dp),allocatable::probA_(:),probB_(:)
    integer :: degree=3,max_iter=-1,n_iter_=0
    character(16) :: kernel='rbf',gamma_rule='scale',decision_function_shape='ovr'
    logical :: converged_=.false.,class_weight_balanced=.false.,break_ties=.false.,shrinking=.true.
    integer :: n_features_in_=0,fit_status_=1
    integer, allocatable :: classes_(:),support_(:),support_original_(:),n_support_(:),n_iter_per_pair_(:)
    real(dp),allocatable::dual_coef_(:,:),intercept_(:),coef_(:,:),class_weight_(:),kkt_violation_(:)
    real(dp), allocatable :: x_fit_(:,:),support_vectors_(:,:)
    type(binary_svm), allocatable :: models_(:)
    type(csr_matrix),allocatable::x_fit_csr_,support_vectors_csr_,coef_csr_
    logical::sparse_fit_=.false.
    real(dp) :: gamma_=0
    character(8)::class_weight_mode='none'
    type(class_weight_map)::class_weights
  contains
    procedure,private::set_weight_mode,set_weight_map
    generic::set_class_weight=>set_weight_mode,set_weight_map
    procedure,private::fit_dense=>svc_fit,fit_csr=>svc_fit_csr
    generic::fit=>fit_dense,fit_csr
    procedure,private::decision_dense=>svc_decision,decision_csr=>svc_decision_csr
    generic::decision_function=>decision_dense,decision_csr
    procedure,private::predict_dense=>svc_predict,predict_csr=>svc_predict_csr
    generic::predict=>predict_dense,predict_csr
    procedure,private::score_dense=>svc_score,score_csr=>svc_score_csr
    generic::score=>score_dense,score_csr
    procedure,private::proba_dense=>svc_proba,proba_csr=>svc_proba_csr
    generic::predict_proba=>proba_dense,proba_csr
    procedure,private::log_proba_dense=>svc_log_proba,log_proba_csr=>svc_log_proba_csr
    generic::predict_log_proba=>log_proba_dense,log_proba_csr
  end type
contains
  subroutine reset_svc_fit(model)
    class(*),intent(inout)::model
    type(svc)::fresh
    select type(model)
    type is(svc)
      fresh%c=model%c;fresh%gamma=model%gamma;fresh%coef0=model%coef0;fresh%tol=model%tol
      fresh%random_state=model%random_state;fresh%probability=model%probability
      fresh%degree=model%degree;fresh%max_iter=model%max_iter;fresh%kernel=model%kernel;fresh%gamma_rule=model%gamma_rule
      fresh%decision_function_shape=model%decision_function_shape;fresh%break_ties=model%break_ties;fresh%shrinking=model%shrinking
      fresh%class_weight_balanced=model%class_weight_balanced;fresh%class_weight_mode=model%class_weight_mode
      fresh%class_weights=model%class_weights
      fresh%kernel_function=>model%kernel_function;fresh%sparse_kernel_function=>model%sparse_kernel_function
      model=fresh
    end select
  end subroutine
  subroutine set_weight_mode(self,mode)
    class(svc),intent(inout)::self
    character(*),intent(in)::mode
    call require(mode=='none'.or.mode=='balanced','SVC class weight mode must be none or balanced')
    self%class_weight_mode=mode;self%class_weight_balanced=.false.
    self%class_weights=class_weight_map()
  end subroutine
  subroutine set_weight_map(self,mapping)
    class(svc),intent(inout)::self
    type(class_weight_map),intent(in)::mapping
    self%class_weight_mode='custom';self%class_weight_balanced=.false.;self%class_weights=mapping
  end subroutine
  function kernel_matrix(self,x,y,training) result(k)
    class(svc), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    logical,optional,intent(in)::training
    logical::fit_geometry
    real(dp), allocatable :: k(:,:)
    fit_geometry=.false.;if(present(training))fit_geometry=training
    select case(trim(self%kernel))
    case('precomputed');k=x
    case('callable')
      call require(associated(self%kernel_function),'svc dense callback is unset')
      k=self%kernel_function(x,y)
      call check_callback(k,size(x,1),size(y,1))
    case default
      k=libsvm_dense_gram(x,y,self%kernel,self%gamma_,self%coef0,self%degree,fit_geometry)
    end select
  end function
  subroutine check_callback(gram,n,m)
    real(dp),intent(in)::gram(:,:)
    integer,intent(in)::n,m
    call require(size(gram,1)==n.and.size(gram,2)==m,'SVC callback matrix shape mismatch')
    call require(all(ieee_is_finite(gram)),'SVC callback matrix must be finite')
  end subroutine
  function sparse_callback(self,x,y)result(gram)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x,y
    real(dp),allocatable::gram(:,:)
    call require(associated(self%sparse_kernel_function),'SVC CSR callback is unset')
    gram=self%sparse_kernel_function(x,y)
    call check_callback(gram,x%n_rows,y%n_rows)
  end function
  subroutine binary_fit(model,gram,target,c,tol,max_iter,shrinking,row_kernel)
    type(binary_svm),intent(inout)::model
    real(dp),intent(in)::gram(:,:),target(:),c(:),tol
    integer,intent(in)::max_iter
    logical,intent(in)::shrinking
    logical,optional,intent(in)::row_kernel
    real(dp)::alpha(size(target)),g(size(target)),q(size(target),size(target)),y(size(target)),qd(size(target))
    real(dp)::gmax,gmax2,best,diff,quad,obj,oldi,oldj,delta,total,ci,cj,di,dj,rho,ub,lb,yg,violation
    integer::n,i,j,k,t,first,last,free_count,active,counter,order(size(target))
    real(dp)::gbar(size(target)),boxes(size(target)),restored(size(target))
    logical::unshrink,ui,uj
    ! LIBSVM C-SVC second-order selection, active-set shrinking and box updates.
    ! Its float Q cache is distinct from the double diagonal and query kernels.
    n=size(target);y=-target;alpha=0;g=-1;gbar=0;boxes=c
    order=[(i,i=1,n)];active=n;counter=min(n,1000)+1;unshrink=.false.
    do j=1,n
      qd(j)=gram(j,j)
      do i=1,n
        if(present(row_kernel))then
          if(row_kernel)then
            q(i,j)=real(real(y(i)*y(j)*gram(j,i),real32),dp)
          else
            q(i,j)=real(real(y(i)*y(j)*gram(i,j),real32),dp)
          end if
        else
          q(i,j)=real(real(y(i)*y(j)*gram(i,j),real32),dp)
        end if
      end do
    end do
    do i=1,n
      if(.not.upper(i))cycle
      do j=1,n
        gbar(j)=gbar(j)+boxes(i)*q(order(j),order(i))
      end do
    end do
    model%n_iter=0;model%converged=.false.
    do while(max_iter==-1.or.model%n_iter<max_iter)
      counter=counter-1
      if(counter==0)then
        counter=min(n,1000)
        if(shrinking)call shrink()
      end if
      block
        logical::optimal
        call select_pair(optimal)
        if(optimal)then
          call reconstruct();active=n
          call select_pair(optimal)
          if(optimal)then
            model%converged=.true.;exit
          end if
          counter=1
        end if
      end block
      j=last;model%n_iter=model%n_iter+1;ci=boxes(i);cj=boxes(j);oldi=alpha(i);oldj=alpha(j)
      if(y(i)/=y(j))then
        quad=qd(order(i))+qd(order(j))+2*q(order(j),order(i));if(quad<=0)quad=1.e-12_dp
        delta=(-g(i)-g(j))/quad;diff=alpha(i)-alpha(j);alpha(i)=alpha(i)+delta;alpha(j)=alpha(j)+delta
        if(diff>0)then
          if(alpha(j)<0)then
            alpha(j)=0;alpha(i)=diff
          end if
        else
          if(alpha(i)<0)then
            alpha(i)=0;alpha(j)=-diff
          end if
        end if
        if(diff>ci-cj)then
          if(alpha(i)>ci)then
            alpha(i)=ci;alpha(j)=ci-diff
          end if
        else
          if(alpha(j)>cj)then
            alpha(j)=cj;alpha(i)=cj+diff
          end if
        end if
      else
        quad=qd(order(i))+qd(order(j))-2*q(order(j),order(i));if(quad<=0)quad=1.e-12_dp
        delta=(g(i)-g(j))/quad;total=alpha(i)+alpha(j);alpha(i)=alpha(i)-delta;alpha(j)=alpha(j)+delta
        if(total>ci)then
          if(alpha(i)>ci)then
            alpha(i)=ci;alpha(j)=total-ci
          end if
        else
          if(alpha(j)<0)then
            alpha(j)=0;alpha(i)=total
          end if
        end if
        if(total>cj)then
          if(alpha(j)>cj)then
            alpha(j)=cj;alpha(i)=total-cj
          end if
        else
          if(alpha(i)<0)then
            alpha(i)=0;alpha(j)=total
          end if
        end if
      end if
      di=alpha(i)-oldi;dj=alpha(j)-oldj
      do k=1,active
        ! Match C++ G[k] += (Q_i[k]*di + Q_j[k]*dj), preserving rounding.
        g(k)=g(k)+(q(order(k),order(i))*di+q(order(k),order(j))*dj)
      end do
      ui=oldi>=ci;uj=oldj>=cj
      if(ui.neqv.(alpha(i)>=ci))then
        do k=1,n
          if(ui)then
            gbar(k)=gbar(k)-ci*q(order(k),order(i))
          else
            gbar(k)=gbar(k)+ci*q(order(k),order(i))
          end if
        end do
      end if
      if(uj.neqv.(alpha(j)>=cj))then
        do k=1,n
          if(uj)then
            gbar(k)=gbar(k)-cj*q(order(k),order(j))
          else
            gbar(k)=gbar(k)+cj*q(order(k),order(j))
          end if
        end do
      end if
    end do
    ub=ieee_value(0._dp,ieee_positive_inf);lb=ieee_value(0._dp,ieee_negative_inf);total=0;free_count=0
    do i=1,active
      yg=y(i)*g(i)
      if(alpha(i)>=boxes(i))then
        if(y(i)<0)then
          ub=min(ub,yg)
        else
          lb=max(lb,yg)
        end if
      else if(alpha(i)<=0)then
        if(y(i)>0)then
          ub=min(ub,yg)
        else
          lb=max(lb,yg)
        end if
      else
        free_count=free_count+1;total=total+yg
      end if
    end do
    rho=ub/2+lb/2;if(free_count>0)rho=total/free_count
    restored(order)=alpha;alpha=restored
    model%dual=alpha*target;model%intercept=rho
    g=matmul(gram,model%dual)+rho-target;violation=0
    do i=1,n
      if(alpha(i)<c(i)-1.e-10_dp)violation=max(violation,-target(i)*g(i))
      if(alpha(i)>1.e-10_dp)violation=max(violation,target(i)*g(i))
    end do
    model%kkt_violation=violation
  contains
    logical function upper(a)result(value)
      integer,intent(in)::a
      value=alpha(a)>=boxes(a)
    end function
    logical function lower(a)result(value)
      integer,intent(in)::a
      ! LIBSVM assigns UPPER before LOWER, including zero/negative capacities.
      value=.not.upper(a).and.alpha(a)<=0
    end function
    logical function free_variable(a)result(value)
      integer,intent(in)::a
      value=.not.upper(a).and..not.lower(a)
    end function
    subroutine select_pair(optimal)
      logical,intent(out)::optimal
      gmax=-huge(1._dp);gmax2=-huge(1._dp);first=0;last=0;best=huge(1._dp)
      do t=1,active
        if(y(t)>0)then
          if(.not.upper(t).and.-g(t)>=gmax)then
            gmax=-g(t);first=t
          end if
        else
          if(.not.lower(t).and.g(t)>=gmax)then
            gmax=g(t);first=t
          end if
        end if
      end do
      if(first==0)then
        optimal=.true.;return
      end if
      i=first
      do j=1,active
        if(y(j)>0)then
          if(lower(j))cycle
          diff=gmax+g(j);gmax2=max(gmax2,g(j));quad=qd(order(i))+qd(order(j))-2*y(i)*q(order(j),order(i))
        else
          if(upper(j))cycle
          diff=gmax-g(j);gmax2=max(gmax2,-g(j));quad=qd(order(i))+qd(order(j))+2*y(i)*q(order(j),order(i))
        end if
        if(diff>0)then
          if(quad<=0)quad=1.e-12_dp
          obj=-(diff*diff)/quad
          if(obj<=best)then
            best=obj;last=j
          end if
        end if
      end do
      optimal=gmax+gmax2<tol.or.last==0
    end subroutine
    subroutine reconstruct()
      integer::a,b,nfree
      if(active==n)return
      g(active+1:)=gbar(active+1:)-1
      nfree=0
      do a=1,active
        if(free_variable(a))nfree=nfree+1
      end do
      if(real(nfree,dp)*n>2._dp*active*(n-active))then
        do a=active+1,n
          do b=1,active
            if(free_variable(b)) &
              g(a)=g(a)+alpha(b)*q(order(b),order(a))
          end do
        end do
      else
        do a=1,active
          if(.not.free_variable(a))cycle
          do b=active+1,n
            g(b)=g(b)+alpha(a)*q(order(b),order(a))
          end do
        end do
      end if
    end subroutine
    logical function be_shrunk(a,g1,g2)result(v)
      integer,intent(in)::a
      real(dp),intent(in)::g1,g2
      v=.false.
      if(alpha(a)>=boxes(a))then
        if(y(a)>0)then
          v=-g(a)>g1
        else
          v=-g(a)>g2
        end if
      else if(alpha(a)<=0)then
        if(y(a)>0)then
          v=g(a)>g2
        else
          v=g(a)>g1
        end if
      end if
    end function
    subroutine shrink()
      integer::a
      real(dp)::g1,g2
      g1=-huge(1._dp);g2=-huge(1._dp)
      do a=1,active
        if(y(a)>0)then
          if(.not.upper(a))g1=max(g1,-g(a))
          if(.not.lower(a))g2=max(g2,g(a))
        else
          if(.not.upper(a))g2=max(g2,-g(a))
          if(.not.lower(a))g1=max(g1,g(a))
        end if
      end do
      if(.not.unshrink.and.g1+g2<=tol*10)then
        unshrink=.true.;call reconstruct();active=n
      end if
      a=1
      do while(a<=active)
        if(be_shrunk(a,g1,g2))then
          active=active-1
          do while(active>=a)
            if(.not.be_shrunk(active+1,g1,g2))then
              call swap_index(a,active+1);exit
            end if
            active=active-1
          end do
        end if
        a=a+1
      end do
    end subroutine
    subroutine swap_index(a,b)
      integer,intent(in)::a,b
      integer::it
      real(dp)::v
      it=order(a);order(a)=order(b);order(b)=it
      v=y(a);y(a)=y(b);y(b)=v
      v=g(a);g(a)=g(b);g(b)=v
      v=gbar(a);gbar(a)=gbar(b);gbar(b)=v
      v=alpha(a);alpha(a)=alpha(b);alpha(b)=v
      v=boxes(a);boxes(a)=boxes(b);boxes(b)=v
    end subroutine
  end subroutine
  subroutine shape_controls(self)
    class(svc),intent(in)::self
    call require(self%decision_function_shape=='ovo'.or.self%decision_function_shape=='ovr','invalid SVC decision shape')
  end subroutine
  subroutine svc_fit(self,x,y,sample_weight,class_weight)
    class(svc),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call check_xy(x,size(y))
    call svc_fit_core(self,y,sample_weight,class_weight,dense=x)
  end subroutine
  subroutine check_svc_csr(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'SVC CSR input must be nonempty')
    call require(all(ieee_is_finite(x%data)),'SVC CSR input must be finite')
  end subroutine
  subroutine svc_fit_csr(self,x,y,sample_weight,class_weight)
    class(svc),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    call check_svc_csr(x);call require(x%n_rows==size(y),'SVC CSR target count mismatch')
    call svc_fit_core(self,y,sample_weight,class_weight,sparse=x)
  end subroutine
  subroutine svc_fit_core(self,y,sample_weight,class_weight,dense,sparse)
    class(svc),intent(inout)::self
    real(dp),optional,intent(in)::dense(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:),class_weight(:)
    real(dp),allocatable::gram(:,:),target(:),weights(:),capacity(:)
    integer,allocatable::ids(:),encoded(:),supports(:),positions(:)
    logical::support(size(y))
    integer::a,b,k,m,n,p,i,j,t,calibration_seed
    type(legacy_random_state)::seed_rng,calibration_rng
    logical::folds_converged
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(self%random_state>=0,'SVC random_state must be nonnegative')
    call shape_controls(self)
    call require(all(ieee_is_finite([self%c,self%tol,self%gamma,self%coef0])),'nonfinite SVC controls')
    call require(self%c>0.and.self%tol>0.and.self%max_iter>=-1,'invalid SVC controls')
    call require(any(self%kernel==[character(16)::'linear','rbf','poly','polynomial','sigmoid','precomputed','callable']),'unknown SVC kernel')
    call require(self%gamma>=0.or.self%gamma==-1,'invalid SVC gamma')
    call require(self%gamma_rule=='scale'.or.self%gamma_rule=='auto','invalid SVC gamma rule')
    call require(self%degree>=0,'invalid SVC degree')
    self%classes_=unique_labels(y);k=size(self%classes_);n=size(y)
    call require(k>=2,'SVC requires at least two classes')
    weights=spread(1._dp,1,n)
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'SVC sample weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'nonfinite SVC sample weights')
      call require(all(sample_weight>=0),'negative SVC sample weights');weights=sample_weight
    end if
    encoded=[(label_index(self%classes_,y(i)),i=1,n)];self%class_weight_=spread(1._dp,1,k)
    call require(any(self%class_weight_mode==[character(8)::'none','balanced','custom']),'invalid SVC class weight mode')
    if(present(class_weight))then
      call require(.not.self%class_weight_balanced.and.self%class_weight_mode=='none','choose configured or explicit SVC class weights')
      call require(size(class_weight)==k,'SVC class weight count mismatch')
      call require(all(ieee_is_finite(class_weight)),'nonfinite SVC class weights')
      call require(all(class_weight>0),'SVC class weights must be positive')
      self%class_weight_=class_weight
    else if(self%class_weight_mode=='custom')then
      call require(.not.self%class_weight_balanced,'choose balanced or custom SVC class weights')
      self%class_weight_=compute_class_weight(self%classes_,y,class_weight=self%class_weights)
    else if(self%class_weight_balanced.or.self%class_weight_mode=='balanced')then
      self%class_weight_=compute_class_weight(self%classes_,y,mode='balanced')
    end if
    capacity=weights*(self%c*self%class_weight_(encoded))
    if(self%class_weight_mode/='custom')call require(all(ieee_is_finite(capacity)),'SVC capacity overflow')
    do a=1,k
      call require(any(weights>0.and.encoded==a),'SVC every class needs positive sample weight')
    end do
    self%sparse_fit_=present(sparse)
    if(allocated(self%x_fit_))deallocate(self%x_fit_)
    if(allocated(self%x_fit_csr_))deallocate(self%x_fit_csr_)
    if(allocated(self%support_vectors_))deallocate(self%support_vectors_)
    if(allocated(self%support_vectors_csr_))deallocate(self%support_vectors_csr_)
    self%gamma_=self%gamma
    if(present(sparse))then
      call require(self%kernel/='precomputed','SVC precomputed inputs must be dense')
      p=sparse%n_cols
      if(self%kernel=='callable')then
        self%x_fit_csr_=sparse;self%gamma_=0
      else
        self%x_fit_csr_=svm_sorted(sparse)
      end if
      if(self%gamma_==-1)then
        self%gamma_=1._dp/p
        if(self%gamma_rule=='scale')then
          self%gamma_=libsvm_scale_gamma(sparse,check_parameter=.true.)
        end if
      end if
      if(self%kernel=='callable')then
        gram=sparse_callback(self,self%x_fit_csr_,self%x_fit_csr_)
      else
        gram=libsvm_sparse_gram(self%x_fit_csr_,self%x_fit_csr_,self%kernel,self%gamma_,self%coef0,self%degree,.true.)
      end if
    else
      p=size(dense,2)
      if(self%kernel=='precomputed')then
        call require(p==n,'SVC precomputed training matrix must be square')
        self%gamma_=0;gram=dense
      else
        self%x_fit_=dense
        if(self%kernel=='callable')self%gamma_=0
        if(self%gamma_==-1)then
          self%gamma_=1._dp/p
          if(self%gamma_rule=='scale')then
            self%gamma_=libsvm_dense_scale_gamma(dense)
          end if
        end if
        gram=kernel_matrix(self,dense,dense,.true.)
      end if
    end if
    call require(all(ieee_is_finite(gram)),'nonfinite SVC Gram matrix')
    if(allocated(self%models_))deallocate(self%models_)
    allocate(self%models_(k*(k-1)/2));m=0;support=.false.;self%converged_=.true.;self%n_iter_=0
    self%n_iter_per_pair_=spread(0,1,size(self%models_));self%kkt_violation_=spread(0._dp,1,size(self%models_))
    self%intercept_=spread(0._dp,1,size(self%models_))
    self%probA_=[real(dp)::];self%probB_=[real(dp)::]
    if(self%probability)then
      self%probA_=spread(0._dp,1,size(self%models_));self%probB_=self%probA_
      call seed_rng%seed(self%random_state)
      calibration_seed=seed_rng%integer_index(huge(1))-1
      call calibration_rng%seed(calibration_seed)
    end if
    do a=1,k-1
      do b=a+1,k
        m=m+1
        supports=pack([(i,i=1,n)],encoded==a.and.weights>0)
        ids=pack([(i,i=1,n)],encoded==b.and.weights>0);ids=[supports,ids]
        target=merge(-1._dp,1._dp,encoded(ids)==a)
        self%models_(m)%first=a;self%models_(m)%second=b
        if(self%probability)then
          if(self%kernel=='precomputed'.or.self%kernel=='callable')then
            call binary_probability(self,gram(ids,ids),target,capacity(ids),calibration_rng,calibration_seed,self%probA_(m),self%probB_(m),folds_converged)
          else if(present(sparse))then
            call binary_probability(self,gram(ids,ids),target,capacity(ids),calibration_rng,calibration_seed,self%probA_(m),self%probB_(m),folds_converged,sparse_features=sparse_rows(self%x_fit_csr_,ids))
          else
            call binary_probability(self,gram(ids,ids),target,capacity(ids),calibration_rng,calibration_seed,self%probA_(m),self%probB_(m),folds_converged,dense_features=dense(ids,:))
          end if
          self%converged_=self%converged_.and.folds_converged
        end if
        call binary_fit(self%models_(m),gram(ids,ids),target,capacity(ids),self%tol,self%max_iter,self%shrinking, &
          row_kernel=self%kernel=='precomputed'.or.self%kernel=='callable')
        target=self%models_(m)%dual;self%models_(m)%dual=spread(0._dp,1,n);self%models_(m)%dual(ids)=target
        support=support.or.abs(self%models_(m)%dual)>0
        self%converged_=self%converged_.and.self%models_(m)%converged
        self%n_iter_per_pair_(m)=self%models_(m)%n_iter;self%n_iter_=max(self%n_iter_,self%models_(m)%n_iter)
        self%intercept_(m)=-self%models_(m)%intercept;self%kkt_violation_(m)=self%models_(m)%kkt_violation
      end do
    end do
    self%support_original_=[integer::];self%n_support_=spread(0,1,k)
    do a=1,k
      supports=pack([(i,i=1,n)],support.and.encoded==a)
      self%n_support_(a)=size(supports);self%support_original_=[self%support_original_,supports]
    end do
    positions=spread(0,1,n);t=0
    do i=1,n
      if(weights(i)>0)then
        t=t+1;positions(i)=t
      end if
    end do
    self%support_=positions(self%support_original_)
    if(self%kernel=='precomputed'.or.self%kernel=='callable')then
      allocate(self%support_vectors_(0,0))
    else if(present(sparse))then
      self%support_vectors_csr_=sparse_rows(self%x_fit_csr_,self%support_original_)
    else
      self%support_vectors_=dense(self%support_original_,:)
    end if
    if(present(sparse).and.self%kernel/='callable'.and.size(self%support_)==0)then
      ! sklearn's empty CSR coefficient constructor retains a single row.
      self%dual_coef_=reshape([real(dp)::],[1,0])
    else
      self%dual_coef_=spread(spread(0._dp,1,k-1),2,size(self%support_))
    end if
    m=0
    do a=1,k-1
      do b=a+1,k
        m=m+1
        do t=1,size(self%support_)
          i=self%support_original_(t)
          if(encoded(i)==a)self%dual_coef_(b-1,t)=-self%models_(m)%dual(i)
          if(encoded(i)==b)self%dual_coef_(a,t)=-self%models_(m)%dual(i)
        end do
      end do
    end do
    call require(all(ieee_is_finite(self%dual_coef_)).and.all(ieee_is_finite(self%intercept_)), &
      'SVC dual coefficients or intercepts are not finite')
    if(k==2)then
      self%dual_coef_=-self%dual_coef_;self%intercept_=-self%intercept_
    end if
    if(allocated(self%coef_))deallocate(self%coef_)
    if(allocated(self%coef_csr_))deallocate(self%coef_csr_)
    if(self%kernel=='linear')then
      if(present(sparse))then
        call sparse_linear_coef(self)
      else
        allocate(self%coef_(size(self%models_),p))
        do m=1,size(self%models_)
          self%coef_(m,:)=matmul(self%models_(m)%dual,dense)
        end do
        if(k>2)self%coef_=-self%coef_
      end if
    end if
    self%n_features_in_=p;self%fit_status_=merge(0,1,self%converged_)
    call ieee_set_status(status)
  end subroutine
  subroutine binary_probability(self,gram,target,capacity,rng,seed,a,b,converged,dense_features,sparse_features)
    class(svc),intent(in)::self
    real(dp),optional,intent(in)::dense_features(:,:)
    type(csr_matrix),optional,intent(in)::sparse_features
    real(dp),allocatable::query_kernel(:,:)
    real(dp),intent(in)::gram(:,:),target(:),capacity(:)
    type(legacy_random_state),intent(inout)::rng
    real(dp),intent(out)::a,b
    logical,intent(out)::converged
    type(binary_svm)::model
    integer,intent(in)::seed
    integer::n,i,j,fold,first,last,tmp
    integer,allocatable::permutation(:),train(:),grouped(:),holdout(:)
    real(dp)::decisions(size(target)),margin
    n=size(target);permutation=[(i,i=1,n)];converged=.true.
    do i=1,n
      j=i+svm_bounded_random(rng,n-i+1);tmp=permutation(i);permutation(i)=permutation(j);permutation(j)=tmp
    end do
    do fold=0,4
      first=fold*n/5+1;last=(fold+1)*n/5
      holdout=permutation(first:last);train=[permutation(:first-1),permutation(last+1:)]
      if(size(train)==0)then
        decisions(holdout)=0
      else if(all(target(train)<0))then
        decisions(holdout)=1
      else if(all(target(train)>0))then
        decisions(holdout)=-1
      else
        ! sklearn sorts labels: -1 precedes +1 in each nested training problem.
        ! Nested train also resets the shared MT19937 state to the fit seed.
        call rng%seed(seed)
        grouped=[pack(train,target(train)>0),pack(train,target(train)<0)]
        call binary_fit(model,gram(grouped,grouped),-target(grouped),capacity(grouped),self%tol,self%max_iter,self%shrinking, &
          row_kernel=self%kernel=='precomputed'.or.self%kernel=='callable')
        converged=converged.and.model%converged
        if(present(dense_features))then
          query_kernel=kernel_matrix(self,dense_features(holdout,:),dense_features(grouped,:))
        else if(present(sparse_features))then
          query_kernel=libsvm_sparse_gram(sparse_rows(sparse_features,holdout),sparse_rows(sparse_features,grouped), &
            self%kernel,self%gamma_,self%coef0,self%degree,.false.)
        else
          query_kernel=gram(holdout,grouped)
        end if
        do i=1,size(holdout)
          margin=0
          do j=1,size(grouped)
            margin=margin+query_kernel(i,j)*model%dual(j)
          end do
          ! LIBSVM predict_values sums support terms before subtracting rho.
          decisions(holdout(i))=(margin+model%intercept)
        end do
      end if
    end do
    call svm_sigmoid_train(decisions,-target,a,b)
  end subroutine
  subroutine sparse_linear_coef(self)
    class(svc),intent(inout)::self
    type(csr_matrix)::row,canonical
    integer::m,i,k,t,nz
    real(dp)::weight
    allocate(self%coef_csr_)
    self%coef_csr_%n_rows=size(self%models_);self%coef_csr_%n_cols=self%x_fit_csr_%n_cols
    allocate(self%coef_csr_%indptr(size(self%models_)+1));self%coef_csr_%indptr(1)=1
    self%coef_csr_%indices=[integer::];self%coef_csr_%data=[real(dp)::]
    row%n_rows=1;row%n_cols=self%x_fit_csr_%n_cols
    allocate(row%indptr(2),row%indices(size(self%x_fit_csr_%data)),row%data(size(self%x_fit_csr_%data)))
    do m=1,size(self%models_)
      t=0
      do i=1,self%x_fit_csr_%n_rows
        weight=self%models_(m)%dual(i);if(size(self%classes_)>2)weight=-weight
        if(weight==0)cycle
        do k=self%x_fit_csr_%indptr(i),self%x_fit_csr_%indptr(i+1)-1
          t=t+1;row%indices(t)=self%x_fit_csr_%indices(k);row%data(t)=weight*self%x_fit_csr_%data(k)
        end do
      end do
      row%indptr=[1,t+1]
      block
        type(csr_matrix)::used
        used%n_rows=1;used%n_cols=row%n_cols;used%indptr=row%indptr
        used%indices=row%indices(:t);used%data=row%data(:t);canonical=sorted_sparse(used,.true.)
      end block
      nz=count(canonical%data/=0)
      self%coef_csr_%indices=[self%coef_csr_%indices,pack(canonical%indices,canonical%data/=0)]
      self%coef_csr_%data=[self%coef_csr_%data,pack(canonical%data,canonical%data/=0)]
      self%coef_csr_%indptr(m+1)=self%coef_csr_%indptr(m)+nz
    end do
  end subroutine
  function pair_margins(self,x)result(z)
    class(svc),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:),gram(:,:)
    integer::m
    call require(allocated(self%models_),'SVC is not fitted');call check_x(x)
    call require(size(x,2)==self%n_features_in_,'SVC feature count mismatch')
    if(self%kernel=='callable')then
      if(self%sparse_fit_)then
        gram=sparse_callback(self,csr_from_dense(x),self%x_fit_csr_)
      else
        gram=kernel_matrix(self,x,self%x_fit_)
      end if
      allocate(z(size(x,1),size(self%models_)))
      do m=1,size(self%models_)
        z(:,m)=matmul(gram(:,self%support_),self%models_(m)%dual(self%support_original_))+self%models_(m)%intercept
      end do
      return
    end if
    if(self%kernel=='precomputed')then
      allocate(z(size(x,1),size(self%models_)))
      do m=1,size(self%models_)
        ! Preserve the reference classifier's compressed support-column convention.
        z(:,m)=matmul(x(:,self%support_),self%models_(m)%dual(self%support_original_))+self%models_(m)%intercept
      end do
      return
    end if
    if(self%sparse_fit_)then
      block
        type(csr_matrix)::query
        query=svm_sorted(csr_from_dense(x))
        gram=libsvm_sparse_gram(query,self%x_fit_csr_,self%kernel,self%gamma_,self%coef0,self%degree,.false.)
      end block
    else
      gram=kernel_matrix(self,x,self%x_fit_)
    end if
    allocate(z(size(x,1),size(self%models_)))
    do m=1,size(self%models_)
      z(:,m)=matmul(gram,self%models_(m)%dual)+self%models_(m)%intercept
    end do
  end function
  function ovr_scores(self,pairs)result(z)
    class(svc),intent(in)::self
    real(dp),intent(in)::pairs(:,:)
    real(dp),allocatable::z(:,:),confidence(:,:)
    integer::m,a,b
    allocate(z(size(pairs,1),size(self%classes_)),confidence(size(pairs,1),size(self%classes_)));z=0;confidence=0
    do m=1,size(self%models_)
      a=self%models_(m)%first;b=self%models_(m)%second
      z(:,a)=z(:,a)+merge(1._dp,0._dp,pairs(:,m)<=0);z(:,b)=z(:,b)+merge(1._dp,0._dp,pairs(:,m)>0)
      confidence(:,a)=confidence(:,a)-pairs(:,m);confidence(:,b)=confidence(:,b)+pairs(:,m)
    end do
    z=z+confidence/(3*(abs(confidence)+1))
  end function
  function svc_decision(self,x)result(z)
    class(svc),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:),pairs(:,:)
    pairs=pair_margins(self,x);z=decision_from_pairs(self,pairs)
  end function
  function svc_decision_csr(self,x)result(z)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:),pairs(:,:)
    pairs=pair_margins_csr(self,x);z=decision_from_pairs(self,pairs)
  end function
  function decision_from_pairs(self,pairs)result(z)
    class(svc),intent(in)::self
    real(dp),intent(in)::pairs(:,:)
    real(dp),allocatable::z(:,:)
    call shape_controls(self)
    if(size(self%classes_)==2)then
      z=pairs
    else if(self%decision_function_shape=='ovo')then
      z=-pairs
    else
      z=ovr_scores(self,pairs)
    end if
  end function
  function pair_margins_csr(self,x)result(z)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::query
    real(dp),allocatable::z(:,:),gram(:,:)
    integer::m
    call require(allocated(self%models_),'SVC is not fitted');call check_svc_csr(x)
    call require(self%sparse_fit_,'SVC CSR query requires a CSR fit')
    call require(x%n_cols==self%n_features_in_,'SVC feature count mismatch')
    if(self%kernel=='callable')then
      gram=sparse_callback(self,x,self%x_fit_csr_)
      allocate(z(x%n_rows,size(self%models_)))
      do m=1,size(self%models_)
        z(:,m)=matmul(gram(:,self%support_),self%models_(m)%dual(self%support_original_))+self%models_(m)%intercept
      end do
      return
    end if
    query=svm_sorted(x)
    gram=libsvm_sparse_gram(query,self%x_fit_csr_,self%kernel,self%gamma_,self%coef0,self%degree,.false.)
    allocate(z(x%n_rows,size(self%models_)))
    do m=1,size(self%models_)
      z(:,m)=matmul(gram,self%models_(m)%dual)+self%models_(m)%intercept
    end do
  end function
  function svc_predict(self,x)result(y)
    class(svc),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer::y(size(x,1))
    y=prediction_from_pairs(self,pair_margins(self,x))
  end function
  function svc_predict_csr(self,x)result(y)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:)
    y=prediction_from_pairs(self,pair_margins_csr(self,x))
  end function
  function prediction_from_pairs(self,z)result(y)
    class(svc),intent(in)::self
    real(dp),intent(in)::z(:,:)
    integer,allocatable::y(:),votes(:,:)
    real(dp),allocatable::scores(:,:)
    integer::i,m,winner
    allocate(y(size(z,1)))
    call shape_controls(self)
    call require(.not.(self%break_ties.and.self%decision_function_shape=='ovo'),'SVC break_ties requires ovr decision shape')
    if(self%break_ties.and.size(self%classes_)>2)then
      scores=ovr_scores(self,z);y=self%classes_(maxloc(scores,dim=2));return
    end if
    allocate(votes(size(z,1),size(self%classes_)));votes=0
    do i=1,size(z,1)
      do m=1,size(self%models_)
        winner=self%models_(m)%first
        if(z(i,m)>=0)winner=self%models_(m)%second
        votes(i,winner)=votes(i,winner)+1
      end do
      y(i)=self%classes_(maxloc(votes(i,:),dim=1))
    end do
  end function
  function svc_proba(self,x)result(values)
    class(svc),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_probability(self)
    values=probabilities_from_pairs(self,pair_margins(self,x))
    call ieee_set_status(status)
  end function
  function svc_proba_csr(self,x)result(values)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_probability(self)
    values=probabilities_from_pairs(self,pair_margins_csr(self,x))
    call ieee_set_status(status)
  end function
  function svc_log_proba(self,x)result(values)
    class(svc),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    values=log(self%predict_proba(x))
    call ieee_set_status(status)
  end function
  function svc_log_proba_csr(self,x)result(values)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    values=log(self%predict_proba(x))
    call ieee_set_status(status)
  end function
  subroutine check_probability(self)
    class(svc),intent(in)::self
    call require(self%probability,'SVC predict_proba requires probability enabled')
    call require(allocated(self%probA_).and.allocated(self%probB_),'SVC probability model is not fitted')
    call require(size(self%probA_)>0.and.size(self%probB_)>0,'SVC was fitted without probability calibration')
  end subroutine
  function probabilities_from_pairs(self,pairs)result(values)
    class(svc),intent(in)::self
    real(dp),intent(in)::pairs(:,:)
    real(dp),allocatable::values(:,:),r(:,:)
    real(dp)::p
    integer::i,m,a,b,k
    k=size(self%classes_);allocate(values(size(pairs,1),k),r(k,k))
    do i=1,size(pairs,1)
      r=0
      do m=1,size(self%models_)
        a=self%models_(m)%first;b=self%models_(m)%second
        p=svm_sigmoid_predict(-pairs(i,m),self%probA_(m),self%probB_(m))
        r(a,b)=min(max(p,1.e-7_dp),1-1.e-7_dp);r(b,a)=1-r(a,b)
      end do
      call svm_multiclass_probability(r,values(i,:))
    end do
  end function
  real(dp) function svc_score(self,x,y,sample_weight) result(v)
    class(svc), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp) function svc_score_csr(self,x,y,sample_weight)result(v)
    class(svc),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
end module
