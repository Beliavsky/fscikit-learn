program reference_column_mixed_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_composition,only:feature_union,column_transformer,transformer_branch,composition_matrix
  use sklearn_preprocessing,only:standard_scaler,maxabs_scaler,robust_scaler,quantile_transformer,simple_imputer,missing_indicator
  use sklearn_feature_selection,only:variance_threshold
  use sklearn_decomposition,only:pca,truncated_svd
  use sklearn_feature_extraction,only:feature_string
  implicit none
  type(column_transformer)::model
  type(composition_matrix)::train,query
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),data(:)
  integer,allocatable::ptr(:),col(:)
  integer::n,p,m,nz,nq,input_storage,layout,branches(3),weight_mode,operation,ios,i,j,calls(2),selection,verbose,selector_calls,slices(6),idx
  integer,allocatable::selected(:)
  real(dp)::threshold
  type(feature_string),allocatable::names(:)
  real(dp),parameter::weights(3)=[0._dp,-2._dp,.5_dp]
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,input_storage,layout,branches,weight_mode,operation,selection,verbose,threshold
    if(ios<0)exit
    if(ios/=0)error stop 'invalid mixed column header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    xd=x%to_dense();qd=q%to_dense();model=column_transformer();calls=0;selector_calls=0
    model%sparse_threshold=threshold;model%verbose_feature_names_out=verbose/=0
    allocate(model%transformers(2))
    do i=1,2
      call setup(model%transformers(i),branches(i),achar(iachar('a')+i-1))
      call choose(model%transformers(i),i)
      if(weight_mode==1)model%transformers(i)%weight=weights(i)
    end do
    call setup(model%remainder,branches(3),'remainder')
    if(weight_mode==1)model%remainder%weight=weights(3)
    if(operation==1.or.operation==3)then
      if(input_storage==0)then
        call model%fit(xd)
      else
        call model%fit(x)
      end if
    else
      if(input_storage==0)then
        train=model%fit_transform_mixed(xd)
      else
        train=model%fit_transform_mixed(x)
      end if
    end if
    if(operation/=2)then
      if((input_storage==0.and.operation/=3).or.(input_storage==1.and.operation==3))then
        query=model%transform_mixed(qd)
      else
        query=model%transform_mixed(q)
      end if
    end if
    write(*,'(*(i0,1x))')model%n_features_in_,model%n_features_out_,merge(1,0,model%sparse_output_),calls,selector_calls
    slices=0
    do i=1,size(model%transformers_)
      idx=0
      if(model%transformers_(i)%name=='a')idx=1
      if(model%transformers_(i)%name=='b')idx=2
      if(model%transformers_(i)%name=='remainder')idx=3
      if(idx>0)slices(2*idx-1:2*idx)=[model%transformers_(i)%output_start_-1,model%transformers_(i)%output_stop_]
    end do
    write(*,'(*(i0,1x))')slices
    names=model%get_feature_names_out()
    do i=1,size(names)
      write(*,'(a)',advance='no')names(i)%text//'|'
    end do
    write(*,'(a)')''
    if(operation==0.or.operation==2)call emit(train)
    if(operation/=2)call emit(query)
  end do
contains
  recursive subroutine setup(branch,code,name)
    type(transformer_branch),intent(out)::branch
    integer,intent(in)::code
    character(*),intent(in)::name
    type(function_transformer)::f
    type(feature_union)::inner
    type(column_transformer)::columns_model
    type(standard_scaler)::standard
    type(maxabs_scaler)::maxabs
    type(robust_scaler)::robust
    type(quantile_transformer)::quantile
    type(simple_imputer)::imputer
    type(variance_threshold)::selector
    type(missing_indicator)::indicator
    type(pca)::principal
    type(truncated_svd)::svd
    branch%name=name
    select case(code)
    case(0)
      branch%action='drop'
    case(1)
      branch%action='passthrough'
    case(2,3)
      f%check_inverse=.false.;f%feature_names_out='one-to-one'
      if(code==2)then
        f%func=>dense_dense;f%func_csr_to_dense=>sparse_dense
      else
        f%func_dense_to_csr=>dense_sparse;f%func_csr=>sparse_sparse
      end if
      allocate(branch%model,source=f)
    case(4)
      standard%with_mean=.false.;allocate(branch%model,source=standard)
    case(5)
      allocate(branch%model,source=maxabs)
    case(6)
      robust%with_centering=.false.;allocate(branch%model,source=robust)
    case(7)
      quantile%n_quantiles=5;quantile%subsample=1000;quantile%random_state=17
      allocate(branch%model,source=quantile)
    case(8)
      allocate(branch%model,source=selector)
    case(9)
      allocate(branch%model,source=imputer)
    case(10)
      indicator%features='all';allocate(branch%model,source=indicator)
    case(11)
      principal%n_components=2;principal%svd_solver='covariance_eigh';allocate(branch%model,source=principal)
    case(12)
      svd%n_components=2;svd%algorithm='randomized';svd%random_state=17;allocate(branch%model,source=svd)
    case(13)
      allocate(inner%transformer_list(2))
      call setup(inner%transformer_list(1),3,'sparse');call setup(inner%transformer_list(2),1,'original')
      allocate(branch%model,source=inner)
    case(14)
      columns_model%sparse_threshold=1
      allocate(columns_model%transformers(2))
      call setup(columns_model%transformers(1),1,'original');columns_model%transformers(1)%columns=[1]
      call setup(columns_model%transformers(2),3,'sparse');columns_model%transformers(2)%columns=[1]
      allocate(branch%model,source=columns_model)
    case(17)
      allocate(inner%transformer_list(2))
      call setup(inner%transformer_list(1),14,'columns');call setup(inner%transformer_list(2),1,'original')
      allocate(branch%model,source=inner)
    case(15,16)
      f%check_inverse=.false.;f%feature_names_out='one-to-one'
      if(code==15)then
        f%func_dense_to_csr=>empty_dense;f%func_csr=>empty_sparse
      else
        f%func_dense_to_csr=>zero_dense;f%func_csr=>zero_sparse
      end if
      allocate(branch%model,source=f)
    end select
  end subroutine
  subroutine choose(branch,which)
    type(transformer_branch),intent(inout)::branch
    integer,intent(in)::which
    integer::k
    select case(selection)
    case(0)
      if(which==1)branch%columns=[1,3]
      if(which==2)branch%columns=[2]
    case(1)
      if(which==1)branch%columns=[4,1,4]
      if(which==2)branch%columns=[3,1]
    case(2)
      if(which==1)branch%mask=[.true.,.false.,.true.,.false.]
      if(which==2)branch%mask=[.false.,.true.,.false.,.false.]
    case(3)
      branch%selector=>choose_dense;branch%selector_csr=>choose_sparse
    case(4)
      if(which==1)allocate(branch%columns(0))
      if(which==2)branch%columns=[2]
    case(5)
      allocate(branch%columns(0))
    case default
      branch%columns=[(modulo(k-1,4)+1,k=1,selection-1000)]
    end select
  end subroutine
  subroutine choose_dense(input,feature_names,indices)
    real(dp),intent(in)::input(:,:)
    type(feature_string),intent(in)::feature_names(:)
    integer,allocatable,intent(out)::indices(:)
    selector_calls=selector_calls+1
    if(selector_calls==1)then
      indices=[size(input,2),1]
    else
      indices=[2]
    end if
  end subroutine
  subroutine choose_sparse(input,feature_names,indices)
    type(csr_matrix),intent(in)::input
    type(feature_string),intent(in)::feature_names(:)
    integer,allocatable,intent(out)::indices(:)
    selector_calls=selector_calls+1
    if(selector_calls==1)then
      indices=[input%n_cols,1]
    else
      indices=[2]
    end if
  end subroutine
  function empty_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=csr_from_dense(a(:,:0))
  end function
  function empty_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    integer::k
    b=csr_from_arrays(a%n_rows,0,[(1,k=1,a%n_rows+1)],[integer::],[real(dp)::])
  end function
  function zero_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=csr_from_dense(0*a)
  end function
  function zero_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    integer::k
    b=csr_from_arrays(a%n_rows,a%n_cols,[(1,k=1,a%n_rows+1)],[integer::],[real(dp)::])
  end function
  function dense_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=2*a;calls(1)=calls(1)+1
  end function
  function sparse_dense(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=2*a%to_dense();calls(1)=calls(1)+1
  end function
  function dense_sparse(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    integer::row,first,last,k,used
    integer,allocatable::indices(:),pointers(:)
    real(dp),allocatable::values(:)
    b=csr_from_dense(3*a,store_zeros=layout==1)
    if(layout==1)then
      do row=1,b%n_rows
        first=b%indptr(row);last=b%indptr(row+1)-1
        b%indices(first:last)=b%indices(last:first:-1);b%data(first:last)=b%data(last:first:-1)
      end do
    else if(layout==2)then
      allocate(indices(2*b%nnz()),values(2*b%nnz()),pointers(b%n_rows+1));used=0;pointers(1)=1
      do row=1,b%n_rows
        do k=b%indptr(row+1)-1,b%indptr(row),-1
          indices(used+1:used+2)=b%indices(k);values(used+1:used+2)=b%data(k)/2;used=used+2
        end do
        pointers(row+1)=used+1
      end do
      b=csr_from_arrays(b%n_rows,b%n_cols,pointers,indices,values)
    end if
    calls(2)=calls(2)+1
  end function
  function sparse_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    b=a;b%data=3*b%data;calls(2)=calls(2)+1
  end function
  subroutine emit(value)
    type(composition_matrix),intent(in)::value
    if(value%is_sparse())then
      write(*,'(*(i0,1x))')1,value%n_rows(),value%n_cols(),value%sparse%nnz()
      write(*,'(*(i0,1x))')value%sparse%indptr
      write(*,'(*(i0,1x))')value%sparse%indices
      write(*,'(*(es25.17e3,1x))')value%sparse%data
    else
      write(*,'(*(i0,1x))')0,value%n_rows(),value%n_cols(),-1
      write(*,'(a)')'';write(*,'(a)')''
      write(*,'(*(es25.17e3,1x))')reshape(transpose(value%dense),[size(value%dense)])
    end if
  end subroutine
end program
