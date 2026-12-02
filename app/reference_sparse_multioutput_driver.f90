program reference_sparse_multioutput_driver
  use sklearn_common,only:dp,require
  use sklearn_multioutput,only:multi_output_regressor,multi_output_classifier,multioutput_probability,label_set
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_linear_model,only:linear_regression,ridge,elastic_net,logistic_regression, &
    passive_aggressive_regressor,passive_aggressive_classifier,perceptron
  use sklearn_neural_network,only:mlp_regressor,mlp_classifier
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb,bernoulli_nb,complement_nb
  use sklearn_neighbors,only:kneighbors_regressor,kneighbors_classifier
  use sklearn_tree,only:decision_tree_regressor,decision_tree_classifier
  implicit none
  type(csr_matrix)::sx,sq,batch,saved_x,saved_q
  integer::layout
  character(20)::layout_arg
  type(multi_output_regressor) :: reg
  type(multi_output_classifier) :: clf
  type(linear_regression) :: ols
  type(ridge) :: ridge_base
  type(elastic_net) :: elastic
  type(sgd_regressor) :: sgdr
  type(kneighbors_regressor) :: knr
  type(decision_tree_regressor) :: tr
  type(logistic_regression) :: lr
  type(gaussian_nb) :: nb
  type(sgd_classifier) :: sgdc
  type(kneighbors_classifier) :: knc
  type(decision_tree_classifier) :: tc
  type(multinomial_nb) :: mn
  type(bernoulli_nb) :: bn
  type(complement_nb) :: cn
  type(passive_aggressive_regressor)::par
  type(passive_aggressive_classifier)::pac
  type(perceptron)::perc
  type(mlp_regressor)::mr
  type(mlp_classifier)::mc
  type(label_set), allocatable :: classes(:)
  type(multioutput_probability), allocatable :: probabilities(:)
  class(*), allocatable :: estimator
  real(dp), allocatable :: x(:,:),query(:,:),ry(:,:),rq(:,:),weights(:),score_weights(:),before(:),after(:)
  real(dp), allocatable :: prediction(:,:)
  integer, allocatable :: cy(:,:),cq(:,:),cuts(:),labels(:,:)
  integer :: mode,base,n,p,m,t,batches,weighted,refit,shrink,probability,average,intercept,i,j,k,f,first,last,unit,out,top
  character(1024) :: input,output
  call get_command_argument(1,input); call get_command_argument(2,output)
  call get_command_argument(3,layout_arg);read(layout_arg,*)layout
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*) mode,base,n,p,m,t,batches,weighted,refit,shrink,probability,average,intercept
  allocate(x(n,p),query(m,p),weights(n),score_weights(m),cuts(batches),classes(t))
  read(unit,*) weights; read(unit,*) score_weights
  if(batches>0) read(unit,*) cuts
  do j=1,t
    read(unit,*) k
    allocate(classes(j)%values(k)); read(unit,*) classes(j)%values
  end do
  do i=1,n
    read(unit,*) x(i,:)
  end do
  do i=1,m
    read(unit,*) query(i,:)
  end do
  if(mode==0) then
    allocate(ry(n,t),rq(m,t))
    do i=1,n
      read(unit,*) ry(i,:)
    end do
    do i=1,m
      read(unit,*) rq(i,:)
    end do
  else
    allocate(cy(n,t),cq(m,t))
    do i=1,n
      read(unit,*) cy(i,:)
    end do
    do i=1,m
      read(unit,*) cq(i,:)
    end do
  end if
  close(unit)
  sx=make_sparse(x);sq=make_sparse(query);saved_x=sx;saved_q=sq
  sgdr%learning_rate='constant'; sgdr%eta0=.02_dp; sgdr%alpha=.001_dp; sgdr%max_iter=4; sgdr%tol=-1
  sgdr%shuffle=.false.; sgdr%average=average; sgdr%fit_intercept=intercept==1
  sgdc%learning_rate='constant'; sgdc%eta0=.02_dp; sgdc%alpha=.001_dp; sgdc%max_iter=4; sgdc%tol=-1
  sgdc%shuffle=.false.; sgdc%average=average; sgdc%fit_intercept=intercept==1; sgdc%loss='log_loss'
  if(probability==0) sgdc%loss='hinge'
  ridge_base%alpha=.7_dp; elastic%alpha=.03_dp; elastic%l1_ratio=.4_dp; elastic%tol=1.e-12_dp
  elastic%max_iter=20000; knr%n_neighbors=3; knr%weights='distance'; knc%n_neighbors=3; knc%weights='distance'
  tr%max_depth=3; tc%max_depth=4; lr%c=.7_dp; lr%tol=1.e-10_dp; lr%max_iter=500
  mn%alpha=.4_dp; bn%alpha=.4_dp; cn%alpha=.4_dp; cn%norm=.true.
  par%shuffle=.false.;par%max_iter=4;par%tol=-1;par%average=average;par%fit_intercept=intercept==1
  pac%shuffle=.false.;pac%max_iter=4;pac%tol=-1;pac%average=average;pac%fit_intercept=intercept==1
  perc%shuffle=.false.;perc%max_iter=4;perc%tol=-1;perc%fit_intercept=intercept==1
  mr%hidden_layer_sizes=[4];mr%max_iter=3;mr%shuffle=.false.
  mc%hidden_layer_sizes=[4];mc%max_iter=3;mc%shuffle=.false.
  if(mode==0) then
    select case(base)
    case(0)
      allocate(estimator,source=ols)
    case(1)
      allocate(estimator,source=ridge_base)
    case(2)
      allocate(estimator,source=elastic)
    case(3)
      allocate(estimator,source=sgdr)
    case(4)
      allocate(estimator,source=knr)
    case(5)
      allocate(estimator,source=tr)
    case(6)
      allocate(estimator,source=mr)
    case(7)
      allocate(estimator,source=par)
    end select
    call prefit_reg(estimator); before=reg_base_predict(estimator)
  else
    select case(base)
    case(0)
      allocate(estimator,source=lr)
    case(1)
      allocate(estimator,source=nb)
    case(2)
      allocate(estimator,source=sgdc)
    case(3)
      allocate(estimator,source=knc)
    case(4)
      allocate(estimator,source=tc)
    case(5)
      allocate(estimator,source=mn)
    case(6)
      allocate(estimator,source=bn)
    case(7)
      allocate(estimator,source=cn)
    case(8)
      allocate(estimator,source=perc)
    case(9)
      allocate(estimator,source=pac)
    case(10)
      allocate(estimator,source=mc)
    end select
    ! Pretrained templates must not leak fitted state into the initial clone.
    call clf%fit(sx,cy(:,:1),estimator)
    deallocate(estimator); allocate(estimator,source=clf%estimators_(1)%estimator_)
    labels=clf%predict(sq); before=real(labels(:,1),dp); clf=multi_output_classifier()
  end if
  open(newunit=out,file=trim(output),status='replace')
  if(batches==0) then
    call fit_all(); call snapshot()
  else
    first=1
    do f=1,batches
      last=cuts(f);batch=make_sparse(x(first:last,:))
      if(mode==0) then
        if(weighted==1) then
          call reg%partial_fit(batch,ry(first:last,:),estimator,sample_weight=weights(first:last))
        else
          call reg%partial_fit(batch,ry(first:last,:),estimator)
        end if
      else
        if(weighted==1) then
          call clf%partial_fit(batch,cy(first:last,:),estimator,classes,weights(first:last))
        else
          call clf%partial_fit(batch,cy(first:last,:),estimator,classes)
        end if
      end if
      call snapshot(); first=last+1
    end do
    if(shrink==1.and.t>1) then
      if(mode==0) then
        call reg%partial_fit(sx,ry(:,:t-1))
      else
        call clf%partial_fit(sx,cy(:,:t-1))
      end if
      call snapshot()
    end if
    if(refit==1) then
      call fit_all(); call snapshot()
    end if
  end if
  if(mode==0) then
    after=reg_base_predict(estimator)
  else
    after=real(clf_base_predict(estimator),dp)
  end if
  write(out,'(*(es25.16e3,1x))') before; write(out,'(*(es25.16e3,1x))') after
  call matrix(x); call matrix(query); write(out,'(*(es25.16e3,1x))') weights
  if(mode==0) then
    call matrix(ry)
  else
    do i=1,n
      write(out,*) cy(i,:)
    end do
  end if
  call unchanged(sx,saved_x);call unchanged(sq,saved_q)
  close(out)
contains
  function make_sparse(a) result(matrix)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::matrix
    integer::r,c,k,ptr(size(a,1)+1),idx(size(a,1)*(2*size(a,2)+1))
    real(dp)::data(size(idx))
    if(layout==0)then
      matrix=csr_from_dense(a);return
    end if
    k=1
    do r=1,size(a,1)
      ptr(r)=k
      do c=size(a,2),1,-1
        idx(k:k+1)=c;data(k:k+1)=[.25_dp*a(r,c),.75_dp*a(r,c)];k=k+2
      end do
      idx(k)=1;data(k)=0;k=k+1
    end do
    ptr(size(a,1)+1)=k
    matrix=csr_from_arrays(size(a,1),size(a,2),ptr,idx,data)
  end function
  subroutine unchanged(a,b)
    type(csr_matrix),intent(in)::a,b
    call require(all(a%data==b%data).and.all(a%indices==b%indices).and.all(a%indptr==b%indptr), &
      'multioutput driver CSR input changed')
  end subroutine
  subroutine fit_all()
    if(mode==0) then
      if(weighted==1) then
        call reg%fit(sx,ry,estimator,weights)
      else
        call reg%fit(sx,ry,estimator)
      end if
    else
      if(weighted==1) then
        call clf%fit(sx,cy,estimator,weights)
      else
        call clf%fit(sx,cy,estimator)
      end if
    end if
  end subroutine
  subroutine matrix(a)
    real(dp), intent(in) :: a(:,:)
    integer :: row
    do row=1,size(a,1)
      write(out,'(*(es25.16e3,1x))') a(row,:)
    end do
  end subroutine
  subroutine snapshot()
    integer :: output_count,c,r
    if(mode==0) then
      output_count=reg%n_outputs_; write(out,*) output_count,reg%n_features_in_,0
      prediction=reg%predict(sq); call matrix(prediction)
      write(out,'(*(es25.16e3,1x))') reg%score(sq,rq(:,:output_count)), &
        reg%score(sq,rq(:,:output_count),score_weights)
      do c=1,output_count
        select type(model=>reg%estimators_(c)%estimator_)
        type is(passive_aggressive_regressor)
          write(out,*) 1
          write(out,'(*(es25.16e3,1x))') model%coef_,model%intercept_,model%t_
        class is(linear_regression)
          write(out,*) 1
          write(out,'(*(es25.16e3,1x))') model%coef_,model%intercept_,0._dp
        type is(sgd_regressor)
          write(out,*) 1
          write(out,'(*(es25.16e3,1x))') model%coef_,model%intercept_,model%t_
        type is(decision_tree_regressor)
          write(out,*) 2,model%node_count_
          do r=1,model%node_count_
            associate(node=>model%nodes_(r))
              write(out,*) node%left,node%right,node%feature,node%n_samples,node%depth, &
                node%threshold,node%value,node%impurity
            end associate
          end do
        class default
          write(out,*) 0
        end select
      end do
    else
      output_count=clf%n_outputs_; top=0
      if(allocated(clf%classes_)) top=size(clf%classes_)
      write(out,*) output_count,clf%n_features_in_,top
      labels=clf%predict(sq)
      do r=1,m
        write(out,*) labels(r,:)
      end do
      write(out,'(es25.16e3)') clf%score(sq,cq(:,:output_count))
      if(probability==1) then
        probabilities=clf%predict_proba(sq)
        do c=1,output_count
          write(out,*) size(probabilities(c)%classes); write(out,*) probabilities(c)%classes
          call matrix(probabilities(c)%values)
        end do
      end if
    end if
  end subroutine
  subroutine prefit_reg(model)
    class(*), intent(inout) :: model
    select type(model)
    class is(linear_regression)
      call model%fit(sx,ry(:,1))
    type is(sgd_regressor)
      call model%fit(sx,ry(:,1))
    type is(passive_aggressive_regressor)
      call model%fit(sx,ry(:,1))
    type is(mlp_regressor)
      call model%fit(sx,ry(:,1))


    end select
  end subroutine
  function clf_base_predict(model) result(values)
    class(*), intent(in) :: model
    integer, allocatable :: values(:)
    select type(model)


    type is(sgd_classifier)
      values=model%predict(sq)
    type is(perceptron)
      values=model%predict(sq)
    type is(passive_aggressive_classifier)
      values=model%predict(sq)
    type is(mlp_classifier)
      values=model%predict(sq)


    class is(multinomial_nb)
      values=model%predict(sq)
    end select
  end function
  function reg_base_predict(model) result(values)
    class(*), intent(in) :: model
    real(dp), allocatable :: values(:)
    select type(model)
    class is(linear_regression)
      values=model%predict(sq)
    type is(sgd_regressor)
      values=model%predict(sq)
    type is(passive_aggressive_regressor)
      values=model%predict(sq)
    type is(mlp_regressor)
      values=model%predict(sq)


    end select
  end function
end program
