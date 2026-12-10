program reference_sequential_composition_driver
  use sklearn,only:dp,sequential_feature_selector,ridge,logistic_regression,pipeline,grid_search_cv,param, &
    composition_matrix,csr_matrix,csr_from_dense,feature_string
  use sklearn_common,only:require
  implicit none
  type(sequential_feature_selector)::selector
  type(ridge)::base,reg
  type(logistic_regression)::lr,tail
  type(pipeline)::inner,model,prefix
  type(grid_search_cv)::search
  type(composition_matrix)::mapped,inverse
  type(csr_matrix)::a,q
  type(feature_string),allocatable::names(:)
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),w(:),prob(:,:),margin(:,:),prediction(:)
  integer,allocatable::labels(:),classified(:)
  logical,allocatable::mask(:)
  integer::n,p,m,task,storage,nested,selector_only,searching,backward,real_labels,unit,out,i,count_features
  character(1024)::input,output
  character(:),allocatable::count_key,base_key
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*)n,p,m,task,storage,nested,selector_only,searching,backward,count_features,real_labels
  allocate(x(n,p),z(m,p),y(n),truth(m),w(n));read(unit,*)y;read(unit,*)truth;read(unit,*)w
  do i=1,n;read(unit,*)x(i,:);enddo
  do i=1,m;read(unit,*)z(i,:);enddo
  close(unit);a=csr_from_dense(x);q=csr_from_dense(z);labels=nint(y)
  selector%n_features_to_select=count_features;selector%cv=3
  if(backward==1)selector%direction='backward'
  base%solver='lsqr';base%alpha=.7_dp;base%tol=1.e-10_dp;base%max_iter=1000
  reg=base;reg%alpha=.3_dp
  lr%solver='lbfgs';lr%c=.8_dp;lr%tol=1.e-10_dp;lr%max_iter=500
  tail=lr;tail%c=1.2_dp
  if(task==0)then
    allocate(selector%estimator,source=base)
  else
    allocate(selector%estimator,source=lr)
  endif
  if(nested==1)then
    allocate(inner%steps(1));inner%steps(1)%name='select';allocate(inner%steps(1)%model,source=selector)
    allocate(model%steps(1+merge(0,1,selector_only==1)));model%steps(1)%name='inner'
    allocate(model%steps(1)%model,source=inner)
    count_key='inner__select__n_features_to_select';base_key='inner__select__estimator__'
  else
    allocate(model%steps(1+merge(0,1,selector_only==1)));model%steps(1)%name='select'
    allocate(model%steps(1)%model,source=selector)
    count_key='select__n_features_to_select';base_key='select__estimator__'
  endif
  if(selector_only==0)then
    model%steps(2)%name='tail'
    if(task==0)then
      allocate(model%steps(2)%model,source=reg)
    else
      allocate(model%steps(2)%model,source=tail)
    endif
  endif
  if(searching==1)then
    call require(storage==0,'reference search expects dense input')
    search%cv=3
    allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
    search%param_grid(1)%axes(1)%name=count_key;search%param_grid(1)%axes(1)%values=[param(1),param(2)]
    if(task==0)then
      search%param_grid(1)%axes(2)%name=base_key//'alpha'
      search%param_grid(1)%axes(2)%values=[param(.1_dp),param(1._dp)]
      search%scoring='r2';call search%fit(x,y)
    else
      search%param_grid(1)%axes(2)%name=base_key//'C'
      search%param_grid(1)%axes(2)%values=[param(.5_dp),param(2._dp)]
      search%scoring='accuracy';call search%fit(x,labels)
    endif
    select type(best=>search%best_estimator_)
    type is(pipeline);model=best
    end select
  else if(storage==0)then
    if(task==0.or.real_labels==1)then
      if(selector_only==1)then
        call model%fit(x,y)
      else
        call model%fit(x,y,sample_weight=w)
      endif
    else
      if(selector_only==1)then
        call model%fit(x,labels)
      else
        call model%fit(x,labels,sample_weight=w)
      endif
    endif
  else
    if(task==0.or.real_labels==1)then
      if(selector_only==1)then
        call model%fit(a,y)
      else
        call model%fit(a,y,sample_weight=w)
      endif
    else
      if(selector_only==1)then
        call model%fit(a,labels)
      else
        call model%fit(a,labels,sample_weight=w)
      endif
    endif
  endif
  mask=support_of(model)
  if(selector_only==1)then
    prefix=model
  else
    prefix=model%slice(1,1)
  endif
  names=prefix%get_feature_names_out()
  if(storage==0)then
    mapped=prefix%transform_mixed(z)
  else
    mapped=prefix%transform_mixed(q)
  endif
  if(allocated(mapped%dense))then
    inverse=prefix%inverse_transform_mixed(mapped%dense)
  else
    inverse=prefix%inverse_transform_mixed(mapped%sparse)
  endif
  open(newunit=out,file=trim(output),status='replace')
  write(out,*)merge(1,0,mask)
  do i=1,size(names);write(out,'(a)')names(i)%text;enddo
  call write_matrix(mapped%to_dense());call write_matrix(inverse%to_dense())
  write(out,*)merge(1,0,mapped%is_sparse()),inverse%source_format()
  if(selector_only==0)then
    if(task==0)then
      prediction=model%predict(z);write(out,'(*(es25.16e3,1x))')prediction
      write(out,'(es25.16e3)')model%score(z,truth)
    else
      classified=model%predict_class(z);write(out,*)classified
      prob=model%predict_proba(z);margin=model%decision_function(z)
      call write_matrix(prob);call write_matrix(margin)
      write(out,'(es25.16e3)')model%score(z,nint(truth))
    endif
  endif
  if(searching==1)then
    write(out,*)search%best_index_
    write(out,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score(:,1)
    write(out,'(*(es25.16e3,1x))')search%cv_results_%std_test_score(:,1)
    write(out,*)search%cv_results_%rank_test_score(:,1)
  endif
  close(out)
contains
  recursive function support_of(model)result(mask)
    class(*),intent(in)::model
    logical,allocatable::mask(:)
    select type(model)
    type is(sequential_feature_selector);mask=model%get_support()
    type is(pipeline);mask=support_of(model%steps(1)%model)
    class default;call require(.false.,'reference pipeline has no selector')
    end select
  end function
  subroutine write_matrix(x)
    real(dp),intent(in)::x(:,:)
    integer::j
    do j=1,size(x,1);write(out,'(*(es25.16e3,1x))')x(j,:);enddo
  end subroutine
end program
